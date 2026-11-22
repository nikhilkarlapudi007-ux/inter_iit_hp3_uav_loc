"""
DEV: offline benchmark of the coarse retrieval from scripts/record_coarse.py records.

Everything a retrieval change can do is re-order or extend the candidate list the verifiers see,
so this script measures, from the recorded 300 dense peaks (+ Swin windows) of every frame:

  * recall@K of the truth (a candidate within HIT_M of the true nadir) for several orderings:
    coarse score, Swin similarity, the local 1 m re-score, hand-weighted fusions, and a logistic
    re-ranker fitted on the --fit records and evaluated on the --eval records;
  * a triage of the frames whose truth is not in the list at all (featureless vs out-scored);
  * how the Swin windows (an independent candidate stream) change recall when interleaved.

    python scripts/retrieval_bench.py --fit dump/coarse_A.jsonl --eval dump/coarse_B.jsonl --max-alt 200
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate_confidence import fit_logreg  # noqa: E402

HIT_M = 30.0
KS = (10, 20, 40, 60, 100, 300)


def load(path, max_alt=0.0, min_alt=0.0):
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_alt:
        recs = [r for r in recs if r["alt"] < max_alt]
    if min_alt:
        recs = [r for r in recs if r["alt"] >= min_alt]
    return recs


def _z(v):
    v = np.asarray(v, float)
    m = np.isfinite(v)
    out = np.zeros_like(v)
    if m.sum() >= 2:
        out[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-9)
    return out


EXTRA_TAGS: list = []      # extra window-descriptor similarities present in the records (sims_<tag>)
BASE_NAMES = ["z_cfog", "z_swin", "z_local", "ratio_best", "log_rank", "has_local", "log_alt"]
LOCAL_TOP = 10 ** 9        # simulate the local 1 m re-score being computed only for the top-N coarse peaks
WINDOW_EVERY = 2           # interleave one Swin window every WINDOW_EVERY slots (2 = the pipeline's 1:1)


def _fill(v):
    v = np.asarray(v, float)
    return np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0.0)


def features(rec):
    """Per-peak feature matrix (n_peaks x F) and the hit labels."""
    P = np.array([[p[0], p[1], p[2], np.nan if p[3] is None else p[3], np.nan if p[4] is None else p[4]]
                  for p in rec["peaks"]], float)
    n = len(P)
    x, y, cf, sw, lo = P.T
    lo = np.where(np.arange(n) < LOCAL_TOP, lo, np.nan)      # local re-score only for the top-N coarse peaks
    d = np.hypot(x - rec["gx"], y - rec["gy"])
    best = cf[0] if n else 1.0
    cols = [_z(cf), _z(_fill(sw)), _z(_fill(lo)),      # standardised scores within the frame
            cf / max(best, 1e-6),                     # ratio to the best peak
            np.log1p(np.arange(n)),                   # coarse rank
            np.isfinite(lo).astype(float),            # local score available (top --local-top only)
            np.full(n, math.log(max(rec["alt"], 1.0)))]
    for tag in EXTRA_TAGS:
        s = rec.get(f"sims_{tag}")
        cols.append(_z(_fill([np.nan if v is None else v for v in s])) if s else np.zeros(n))
    return np.c_[tuple(cols)], d <= HIT_M, d


def order_scores(rec, how, model=None):
    F, hit, d = features(rec)
    if how == "coarse":
        s = -np.arange(len(hit), dtype=float)
    elif how == "swin":
        s = F[:, 1]
    elif how == "local":
        s = np.where(F[:, 5] > 0, F[:, 2], -1e9)       # peaks without a local score go last
    elif how == "fused3":
        s = F[:, 0] + F[:, 1] + F[:, 2]
    elif how.startswith("fused="):
        w = float(how.split("=")[1])
        s = F[:, 0] + w * F[:, 1]
    elif how in EXTRA_TAGS:                              # another window descriptor alone
        s = F[:, len(BASE_NAMES) + EXTRA_TAGS.index(how)]
    elif how.startswith("fused+"):                       # z_cfog + z_swin + z_<tag>
        tag = how.split("+", 1)[1]
        s = F[:, 0] + F[:, 1] + F[:, len(BASE_NAMES) + EXTRA_TAGS.index(tag)]
    elif how == "fused_all":                             # z_cfog + z_swin + every extra descriptor
        s = F[:, 0] + F[:, 1] + F[:, len(BASE_NAMES):].sum(axis=1)
    elif how == "logistic":
        X = (F - model["mean"]) / model["std"]
        s = X @ model["w"] + model["b"]
    else:
        raise ValueError(how)
    return s, hit, d


def recall_at(recs, how, model=None, with_windows=False, nms_frac=0.2):
    hits = np.zeros(len(KS)); n = 0
    for rec in recs:
        if not rec["peaks"]:
            n += 1
            continue
        s, hit, d = order_scores(rec, how, model)
        order = np.argsort(-s, kind="stable")
        seq = [("p", int(i)) for i in order]
        if with_windows:   # interleave the recorded Swin windows as an independent stream: one window every
            win = [(w[0], w[1]) for w in rec["swin_windows"]]          # WINDOW_EVERY slots (2 = d0 s0 d1 s1 ...)
            merged, seen = [], []
            nms = nms_frac * rec["footprint_m"] * 0.8
            P = rec["peaks"]
            pi = wi = 0
            while pi < len(seq) or wi < len(win):
                take_window = wi < len(win) and (pi >= len(seq) or (len(merged) + 1) % WINDOW_EVERY == 0)
                if take_window:
                    xy = win[wi]; wi += 1
                else:
                    item = seq[pi]; pi += 1
                    xy = (P[item[1]][0], P[item[1]][1])
                if all(math.hypot(xy[0] - q[0], xy[1] - q[1]) > nms for q in seen):
                    seen.append(xy); merged.append(xy)
            dists = [math.hypot(x - rec["gx"], y - rec["gy"]) for x, y in merged]
            first = next((i for i, dd in enumerate(dists) if dd <= HIT_M), 10 ** 9)
        else:
            first = next((i for i, j in enumerate(order) if hit[j]), 10 ** 9)
        hits += np.array([first < k for k in KS], float)
        n += 1
    return hits / max(n, 1)


def fit_reranker(recs, l2=2.0):
    X, y = [], []
    for rec in recs:
        if not rec["peaks"]:
            continue
        F, hit, _ = features(rec)
        if not hit.any():
            continue                       # frames without a reachable truth carry no ranking signal
        X.append(F); y.append(hit.astype(float))
    X = np.vstack(X); y = np.concatenate(y)
    mean, std = X.mean(0), X.std(0) + 1e-9
    w, b = fit_logreg((X - mean) / std, y, l2=l2, iters=4000, lr=0.2)
    return dict(w=w, b=b, mean=mean, std=std, n_pos=int(y.sum()), n=len(y))


def triage(recs):
    out = dict(n=len(recs), in_list=0, in_top40=0, out_of_list=0, near_miss=0, featureless=0, outscored=0)
    ratios = []
    for rec in recs:
        if not rec["peaks"]:
            out["out_of_list"] += 1; continue
        _, hit, d = features(rec)
        if hit.any():
            out["in_list"] += 1
            out["in_top40"] += int(np.argmax(hit) < 40)
            continue
        out["out_of_list"] += 1
        if d.min() <= 150:
            out["near_miss"] += 1
        r = rec["truth_score"] / max(rec["best_score"], 1e-6) if np.isfinite(rec["truth_score"]) else float("nan")
        ratios.append(r)
        if np.isfinite(r) and r < 0.5:
            out["featureless"] += 1          # the truth scores far below the look-alikes: no structure to match
        else:
            out["outscored"] += 1            # the truth scores well but 300 look-alikes score higher
    out["truth_over_best_median_out_of_list"] = float(np.nanmedian(ratios)) if ratios else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--eval", type=Path, nargs="+", required=True)
    ap.add_argument("--max-alt", type=float, default=0.0)
    ap.add_argument("--min-alt", type=float, default=0.0)
    ap.add_argument("--save-model", type=Path, default=None,
                    help="write the logistic re-ranker (features z_cfog, z_swin, z_local, log_rank, has_local) "
                         "fitted on the fit set with --local-top peaks re-scored, for hybrid.satwarp.rerank_model")
    ap.add_argument("--local-top", type=int, default=0, help="with --save-model: peaks re-scored at 1 m online")
    ap.add_argument("--model-tags", nargs="*", default=[],
                    help="with --save-model: extra window-descriptor tags (sims_<tag> in the records) to include")
    a = ap.parse_args()
    fit = load(a.fit, a.max_alt, a.min_alt)
    ev = [r for p in a.eval for r in load(p, a.max_alt, a.min_alt)]
    EXTRA_TAGS[:] = sorted({k[5:] for r in fit + ev for k in r if k.startswith("sims_")})
    print(f"fit: {len(fit)} frames ({a.fit.name}); eval: {len(ev)} frames ({', '.join(p.name for p in a.eval)})"
          + (f"; extra descriptors: {EXTRA_TAGS}" if EXTRA_TAGS else ""))
    print("\ntriage of the eval frames:", json.dumps(triage(ev)))
    model = fit_reranker(fit)
    names = BASE_NAMES + [f"z_{t}" for t in EXTRA_TAGS]
    print("\nlogistic re-ranker (fit on the fit set): weights", {n: round(float(w), 2) for n, w in zip(names, model["w"])},
          f"({model['n_pos']} positives / {model['n']} peaks)")
    print(f"\nrecall@K of the truth (<= {HIT_M:g} m) on the eval frames, dense peaks only")
    print(f"{'ordering':34s}" + "".join(f"  K={k:<4d}" for k in KS))
    hows = ["coarse", "swin", "local", "fused=0.5", "fused=1", "fused=2", "fused3"]
    hows += EXTRA_TAGS + [f"fused+{t}" for t in EXTRA_TAGS] + (["fused_all"] if EXTRA_TAGS else []) + ["logistic"]
    for how in hows:
        r = recall_at(ev, how, model)
        print(f"{how:34s}" + "".join(f"  {x:6.1%}" for x in r))
    print(f"\nwith the Swin windows interleaved as a second stream (one window every N slots)")
    global WINDOW_EVERY, LOCAL_TOP
    for every in (2, 4, 8):
        WINDOW_EVERY = every
        for how in ("fused=2", "logistic"):
            r = recall_at(ev, how, model, with_windows=True)
            print(f"{how + f' + windows 1/{every}':34s}" + "".join(f"  {x:6.1%}" for x in r))
    WINDOW_EVERY = 2
    print(f"\nlocal 1 m re-score computed only for the top-N coarse peaks (online cost ~40 ms per peak)")
    for top in (0, 30, 60, 100, 150):
        LOCAL_TOP = top
        m = fit_reranker(fit)
        r = recall_at(ev, "logistic", m)
        print(f"{f'logistic, local top {top}':34s}" + "".join(f"  {x:6.1%}" for x in r))
    LOCAL_TOP = 10 ** 9
    if a.save_model:
        # the online model uses the per-peak features the pipeline can compute: no altitude, no best-ratio,
        # no extra descriptors (unless their index is deployed); local re-score for the top --local-top peaks
        LOCAL_TOP = a.local_top if a.local_top > 0 else 0
        keep = [BASE_NAMES.index(n) for n in ("z_cfog", "z_swin", "z_local", "log_rank", "has_local")]
        for t in a.model_tags:
            if t not in EXTRA_TAGS:
                raise SystemExit(f"--model-tags {t}: no sims_{t} column in the records")
            keep.append(len(BASE_NAMES) + EXTRA_TAGS.index(t))
        X, y = [], []
        for rec in fit:
            if not rec["peaks"]:
                continue
            F, hit, _ = features(rec)
            if hit.any():
                X.append(F[:, keep]); y.append(hit.astype(float))
        X = np.vstack(X); y = np.concatenate(y)
        mean, std = X.mean(0), X.std(0) + 1e-9
        w, b = fit_logreg((X - mean) / std, y, l2=2.0, iters=4000, lr=0.2)
        m = dict(features=["z_cfog", "z_swin", "z_local", "log_rank", "has_local"] + [f"z_{t}" for t in a.model_tags],
                 w=w.tolist(), b=float(b), mean=mean.tolist(), std=std.tolist(), local_top=int(a.local_top),
                 extra_tags=list(a.model_tags), fitted_on=str(a.fit), n_frames=len(fit), n_pos=int(y.sum()))
        a.save_model.write_text(json.dumps(m, indent=2))
        r = recall_at(ev, "logistic", _expand(m, keep, len(BASE_NAMES) + len(EXTRA_TAGS)))
        print(f"\nsaved {a.save_model} (local_top {a.local_top}); eval recall@K:" + "".join(f"  {x:6.1%}" for x in r))
        LOCAL_TOP = 10 ** 9
    return 0


def _expand(m, keep, width):
    """Embed the saved (reduced-feature) model into the benchmark's full feature layout."""
    w = np.zeros(width); mean = np.zeros(width); std = np.ones(width)
    for j, k in enumerate(keep):
        w[k], mean[k], std[k] = m["w"][j], m["mean"][j], m["std"][j]
    return dict(w=w, b=m["b"], mean=mean, std=std)


if __name__ == "__main__":
    sys.exit(main())
