#!/usr/bin/env python3
"""End-to-end test of a team folder through the serve protocol (team_kit/interface/SPEC.md section 3), without Docker.

Starts ``<team>/code/run serve`` with the /data paths given by environment variables, waits for READY, sends the
metadata header and then one row at a time. Before each row, the images folder holds only that image (SPEC). Each
answer is timed from the row being sent to its RESULT line; > 30 s counts as no_match (as in the final), > 60 s or a
crash restarts the server. The priors (lat_sc / lon_sc) are taken from an earlier benchmark CSV (``prior_lat`` /
``prior_lon``), so the answers can be compared frame by frame with that run. Truth columns are never sent.
Scores with the kit's own team_kit/harness/score.py.

    python scripts/serve_test.py --team <team folder> --preprocess <map artefacts> --images <dir> --metadata <csv>
        --priors-from <bench.csv> --out <dir> [--limit N]
"""
import argparse
import csv
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", type=Path, required=True)
    ap.add_argument("--preprocess", type=Path, required=True, help="map artefacts (the /data/preprocess of serve)")
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--priors-from", type=Path, required=True, help="bench.csv whose prior_lat / prior_lon are used")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "tmp"; img_dir = a.out / "dataset" / "images"
    for d in (tmp, img_dir):
        d.mkdir(parents=True, exist_ok=True)
    pri = {r["filename"]: r for r in csv.DictReader(open(a.priors_from))}
    rows = [r for r in csv.DictReader(open(a.metadata)) if r["filename"] in pri]
    if a.limit:
        rows = rows[: a.limit]
    # resume: frames answered by an earlier (killed) run of this test are kept and not sent again
    part = a.out / "results.partial.csv"
    done = {}
    if part.exists():
        for x in csv.DictReader(open(part)):
            done[x["filename"]] = x
        print(f"resuming: {len(done)} frames already answered", flush=True)
    pf = open(part, "a", newline="")
    pw = csv.DictWriter(pf, fieldnames=["filename", "status", "lat", "lon", "confidence", "seconds", "reason"])
    if not done:
        pw.writeheader(); pf.flush()
    header = [c for c in rows[0].keys() if c not in ("lat_gtruth", "lon_gtruth")]
    env = dict(os.environ, GEOLOC_MODELS=str(a.team / "models"), GEOLOC_PREPROCESS=str(a.preprocess),
               GEOLOC_IMAGES=str(img_dir), GEOLOC_TMP=str(tmp), HOME=str(tmp))
    errlog = open(a.out / "serve.stderr.log", "w")

    def start():
        p = subprocess.Popen([sys.executable, str(a.team / "code" / "run"), "serve"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=errlog, text=True, bufsize=1, env=env)
        t0 = time.time()
        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit("server exited before READY (see serve.stderr.log)")
            if line.strip() == "READY":
                break
        print(f"READY after {time.time() - t0:.1f} s", flush=True)
        w = csv.writer(p.stdin); w.writerow(header); p.stdin.flush()
        return p, w

    p, w = start()
    res_rows, timing = [], []
    fails = 0
    for i, r in enumerate(rows):
        if r["filename"] in done:
            x = done[r["filename"]]
            res_rows.append({k: x[k] for k in ("filename", "status", "lat", "lon", "confidence")})
            timing.append(dict(filename=x["filename"], seconds=float(x["seconds"]), reason=x["reason"]))
            continue
        for f in img_dir.iterdir():
            f.unlink()
        shutil.copy2(a.images / r["filename"], img_dir / r["filename"])
        r = dict(r); r["lat_sc"], r["lon_sc"] = pri[r["filename"]]["prior_lat"], pri[r["filename"]]["prior_lon"]
        t0 = time.time()
        w.writerow([r[c] for c in header]); p.stdin.flush()
        ans, why = None, ""
        while True:
            left = 60.0 - (time.time() - t0)
            if left <= 0:
                why = "no answer in 60 s"; break
            ready, _, _ = select.select([p.stdout], [], [], left)
            if not ready:
                continue
            line = p.stdout.readline()
            if not line:
                why = "crash"; break
            if line.startswith(f"RESULT,{r['filename']},"):
                ans = line.strip().split(","); break
        dt = time.time() - t0
        status, lat, lon, conf = "no_match", "", "", ""
        if ans is not None and len(ans) >= 6 and ans[2] == "match" and dt <= 30.0:
            status, lat, lon, conf = "match", ans[3], ans[4], ans[5]
        elif ans is not None and dt > 30.0:
            why = "late (> 30 s)"
        res_rows.append(dict(filename=r["filename"], status=status, lat=lat, lon=lon, confidence=conf))
        timing.append(dict(filename=r["filename"], seconds=round(dt, 3), reason=why))
        pw.writerow(dict(res_rows[-1], seconds=round(dt, 3), reason=why)); pf.flush()
        print(f"[{i + 1}/{len(rows)}] {r['filename']} {status} {dt:.1f} s {why}", flush=True)
        if ans is None:
            fails += 1
            p.kill(); p.wait()
            if fails >= 3:
                print("three failures in sequence: the rest counts as no_match", flush=True)
                break
            p, w = start()
        else:
            fails = 0
    try:
        p.stdin.close(); p.wait(timeout=30)
    except Exception:
        p.kill()
    for name, data, cols in (("results.csv", res_rows, ["filename", "status", "lat", "lon", "confidence"]),
                             ("timing.csv", timing, ["filename", "seconds", "reason"])):
        with open(a.out / name, "w", newline="") as fh:
            dw = csv.DictWriter(fh, fieldnames=cols); dw.writeheader(); dw.writerows(data)
    sub = a.out / "metadata_subset.csv"           # score only the frames sent
    sent = {x["filename"] for x in res_rows}
    with open(a.metadata) as fi, open(sub, "w", newline="") as fo:
        rd = csv.DictReader(fi); dw = csv.DictWriter(fo, fieldnames=rd.fieldnames); dw.writeheader()
        dw.writerows(x for x in rd if x["filename"] in sent)
    sys.path.insert(0, str(ROOT / "team_kit" / "harness"))
    import score as kit_score
    s = kit_score.score(str(a.out / "results.csv"), str(sub))
    kit_score.print_report(s)
    secs = [t["seconds"] for t in timing]
    print(f"latency: total {sum(secs):.0f} s, mean {sum(secs) / max(len(secs), 1):.1f} s, max {max(secs):.1f} s; "
          f"> 30 s: {sum(x > 30 for x in secs)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
