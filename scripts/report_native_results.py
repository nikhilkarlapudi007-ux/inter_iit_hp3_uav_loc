"""Results package of the midterm evidence run (for the team's report; NOT part of the submission ZIP).

    python scripts/report_native_results.py --run runs/iit_6621_midterm_native --out midterm_results

Copies the run's files and writes RESULTS.md: every metric of the run (points / max and %, sigma bands,
availability, errors, altitude bands, latency, memory), computed from the official score.json,
timing.csv, runtime_profile.csv and summary.json. Scores are given as points out of 10 x N.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANDS_FINE = [(0, 120), (120, 160), (160, 200), (200, 250), (250, 400)]


def pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "–"


def pts(a, b):
    return f"{a} / {b} ({pct(a, b)})"


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def group_stats(name, imgs):
    n = len(imgs)
    ans = [r for r in imgs if r["points"] != 0 or r["error_m"] is not None and r["answered"]]
    ans = [r for r in imgs if r["answered"]]
    p = sum(r["points"] for r in imgs)
    ratios = [r["error_m"] / r["sigma_m"] for r in ans]
    errs_ok = [r["error_m"] for r in ans if r["error_m"] / r["sigma_m"] <= 1]
    return {
        "group": name, "images": n, "points / max (%)": pts(p, 10 * n),
        "answered": f"{len(ans)} ({pct(len(ans), n)})",
        "≤1σ": sum(x <= 1 for x in ratios), "1–2σ": sum(1 < x <= 2 for x in ratios),
        "2–4σ": sum(2 < x <= 4 for x in ratios), "4–8σ": sum(4 < x <= 8 for x in ratios),
        "wrong >8σ": sum(x > 8 for x in ratios), "declined": n - len(ans),
        "points / answer": f"{p / len(ans):.2f}" if ans else "–",
        "median / p90 error (≤1σ)": (f"{np.median(errs_ok):.1f} / {np.percentile(errs_ok, 90):.1f} m"
                                     if errs_ok else "–"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "iit_6621_midterm_native")
    ap.add_argument("--out", type=Path, default=ROOT / "midterm_results")
    a = ap.parse_args()
    run, out = a.run, a.out
    (out / "run_files").mkdir(parents=True, exist_ok=True)
    for f in ["results.csv", "score.json", "summary.json", "runtime_profile.csv", "timing.csv",
              "metadata_used.csv", "serve.stderr.log"]:
        shutil.copy2(run / f, out / "run_files" / f)

    score = json.load(open(run / "score.json", encoding="utf-8"))
    summ = json.load(open(run / "summary.json", encoding="utf-8"))
    status = {r["filename"]: r["status"] for r in csv.DictReader(open(run / "results.csv", encoding="utf-8"))}
    imgs = [dict(r, answered=status.get(r["filename"]) == "match") for r in score["per_image"]]
    timing = list(csv.DictReader(open(run / "timing.csv", encoding="utf-8")))
    prof = list(csv.DictReader(open(run / "runtime_profile.csv", encoding="utf-8")))
    secs = np.array([float(t["seconds"]) for t in timing if t["seconds"]])
    mems = np.array([float(p["mem_peak_mib"]) for p in prof if p["mem_peak_mib"]])

    # per-image table for the report (one row per image)
    with open(out / "per_image_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "alt_m", "sigma_m", "status", "error_m", "error_over_sigma", "points", "seconds"])
        tsec = {t["filename"]: t["seconds"] for t in timing}
        for r in imgs:
            e = r["error_m"]
            w.writerow([r["filename"], f"{r['alt']:.1f}", f"{r['sigma_m']:.2f}", status[r["filename"]],
                        "" if e is None else f"{e:.2f}", "" if e is None else f"{e / r['sigma_m']:.3f}",
                        r["points"], tsec.get(r["filename"], "")])

    overall = group_stats("ALL", imgs)
    official = [group_stats(f"{k} (official band)", [r for r in imgs if _band(r["alt"]) == k])
                for k in score["by_altitude"]]
    fine = [group_stats(f"{lo}–{hi} m", [r for r in imgs if lo < r["alt"] <= hi]) for lo, hi in BANDS_FINE]
    fine = [g for g in fine if g["images"]]
    n = len(imgs)
    ans = [r for r in imgs if r["answered"]]
    cum = {k: sum(r["error_m"] / r["sigma_m"] <= k for r in ans) for k in (1, 2, 4, 8)}
    cols = ["group", "images", "points / max (%)", "answered", "≤1σ", "1–2σ", "2–4σ", "4–8σ", "wrong >8σ",
            "declined", "points / answer", "median / p90 error (≤1σ)"]

    host = summ.get("host", {})
    lines = [
        "# Midterm Evidence Run: Results (Team IIT_6621)",
        "",
        "This package is **not part of the submission ZIP**. It holds the results of the evidence run for the team's report. All numbers are computed from the run's own files in `run_files/` (official `score.py` output and the harness logs).",
        "",
        "## Run setup",
        "",
        "- **Solution:** the frozen submission, freeze value `" + summ["submission"]["freeze_value"] + "`. Frozen `code/`, `models/` and `preprocess/` were verified and extracted from `solution.tar`.",
        "- **Data:** all 500 development images, order `--shuffle 0`. The dev metadata is used as supplied, so **the prior (`lat_sc`, `lon_sc`) equals the ground truth.** Our internal benchmark with simulated 5 km offsets is a separate test (2990 / 5000 points, 59.8 %).",
        "- **Harness:** `scripts/native_harness.py`. It runs the kit's harness logic (serve protocol, 30 s late rule, 60 s hard limit, restarts, validator, official scorer) with `python code/run serve` instead of `docker run`.",
        f"- **Host:** {host.get('os', '')}; CPU {host.get('cpu', '')} ({host.get('cpus_logical', '')} threads); GPU {host.get('gpu', '')}; Python {host.get('python', '')}.",
        "- **Not measured on a Jetson Orin NX 16 GB at 15 W.** Power and energy are not available on a PC.",
        "",
        "## Headline",
        "",
        f"- **Points:** **{pts(score['total_points'], 10 * n)}**. Official accuracy {score['accuracy']:.4f}, 95 % CI {score['accuracy_ci95'][0]:.4f}–{score['accuracy_ci95'][1]:.4f}.",
        f"- **Answered (availability):** {overall['answered']}. Points per answer {overall['points / answer']}.",
        f"- **Outcomes:** {overall['≤1σ']} within 1σ (+10), {overall['1–2σ']} within 1–2σ (+6), {overall['2–4σ']} within 2–4σ (+3), {overall['4–8σ']} within 4–8σ (0), **{overall['wrong >8σ']} wrong** (−20), {overall['declined']} declined (0).",
        f"- **Error of correct answers (≤ 1σ), median / p90:** {overall['median / p90 error (≤1σ)']}. Official median / p90 over all answers: {score['overall']['median_error_m']:.1f} / {score['overall']['p90_error_m']:.1f} m.",
        f"- **Run health:** valid output {summ['valid']}; late {summ['late']}, timeouts {summ['timeouts']}, crashes {summ['crashes']}, restarts {summ['restarts']}; start-up {summ['startups_s']} s.",
        "",
        "## Answers within kσ (cumulative)",
        "",
        md([{"k": f"≤{k}σ", "images": cum[k], "% of all 500": pct(cum[k], n), "% of answered": pct(cum[k], len(ans))}
            for k in (1, 2, 4, 8)], ["k", "images", "% of all 500", "% of answered"]),
        "",
        "## By altitude: official bands (harness/score.py)",
        "",
        md(official, cols),
        "",
        "## By altitude: finer bands",
        "",
        md(fine, cols),
        "",
        "## Overall",
        "",
        md([overall], cols),
        "",
        "## Latency per image (time from metadata row sent to RESULT line received)",
        "",
        md([{"mean": f"{secs.mean():.2f} s", "median": f"{np.median(secs):.2f} s",
             "p90": f"{np.percentile(secs, 90):.2f} s", "p95": f"{np.percentile(secs, 95):.2f} s",
             "max": f"{secs.max():.2f} s", "> 30 s": int((secs > 30).sum()),
             "total (latency tie-breaker)": f"{summ['latency_total_s']:.1f} s"}],
           ["mean", "median", "p90", "p95", "max", "> 30 s", "total (latency tie-breaker)"]),
        "",
        "## Memory",
        "",
        f"- **Host used RAM:** idle {summ['profile']['idle_mem_mib']} MiB; per-image peak median {np.median(mems):.0f} MiB, max {mems.max():.0f} MiB; run peak {summ['profile']['mem_peak_mib']} MiB.",
        "- **Scope:** this is whole-machine RAM, including other programs. The GPU VRAM is separate on a PC and is not included.",
        "",
        "## Storage (freeze.json)",
        "",
        "- " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in summ["submission"]["storage_bytes"].items()),
        "",
        "## Files",
        "",
        "- `run_files/`: the run's own outputs, unchanged:",
        "  - `results.csv`, `score.json`, `summary.json`, `runtime_profile.csv`, `timing.csv`;",
        "  - `metadata_used.csv` (the order used);",
        "  - `serve.stderr.log` (the solution's log).",
        "- `per_image_results.csv`: one row per image with altitude, σ, status, error, error/σ, points and seconds.",
        "- Regenerate with `python scripts/report_native_results.py --run runs/iit_6621_midterm_native --out midterm_results`.",
    ]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((out / "RESULTS.md").read_text(encoding="utf-8"))


def _band(alt):
    for lo, hi, k in ((0, 300, "0-300 m"), (300, 1000, "300-1000 m"), (1000, 2000, "1000-2000 m")):
        if alt < hi:
            return k
    return ">=2000 m"


if __name__ == "__main__":
    main()
