"""
v5 step 7b (docs/V5_EXPERIMENTS.md): budget-faithful cascade simulation for the satwarp rescue placement.

The Set B run of v5 showed that the rescue (after satwarp's 12 s cap) leaves less than LightGlue's 8 s minimum on
almost every frame where it runs, so LightGlue is skipped there.  scripts/fit_hybrid.simulate did not show this on
Set A because the record-all run has uncapped satwarp times.  This simulator applies the production time rules:

  t = t_coarse
  satwarp (pre-rescue): min(t, cap) with cap = hybrid.satwarp.max_time_s (12 s); runs if >= 1.5 s left
  rescue:  only where satwarp's rule failed; needs its recorded time + 1.5 s (v2 minimum) left, else skipped
  lg:      runs if >= 8 s left (lg_localizer._MIN_TIME)
  v2:      runs if >= 1.5 s left
  + agreement rule and the v2-alone limits as in fit_hybrid.simulate.

Variants (all scored on the same record): v4 (no rescue), v5 as run (rescue right after satwarp), rescue after
LightGlue, and rescue right after satwarp only when it still leaves LightGlue its 8 s.

Approximation: where the uncapped pre-rescue satwarp time is above the cap, the recorded satwarp outcome is used as
if it had been reached within the cap (same for every variant).

    python scripts/sim_budget_v5.py --bench dump/v5/v5_A.csv [--lg-gate weights/confidence_model_dense_lg_v5.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from calibrate_confidence import points  # noqa: E402
import fit_hybrid as fh  # noqa: E402
from fit_gates_v5 import add_pre_branch, apply_lg  # noqa: E402

MIN = dict(lg=8.0, satwarp=1.5, v2=1.5)
VARIANTS = {
    "v4: no rescue": ["swpre", "lg", "v2"],
    "v5 as run: rescue right after satwarp": ["swpre", "rescue", "lg", "v2"],
    "rescue after LightGlue": ["swpre", "lg", "rescue", "v2"],
    "rescue after satwarp only if LightGlue keeps 8 s": ["swpre", "rescue_if_lg", "lg", "v2"],
}


def simulate(df, acc, steps, budget=25.0, cap=12.0, v2max=370.0, contra=15):
    pts = np.zeros(len(df)); used = [""] * len(df); lg_skipped = 0; rescue_ran = 0
    for i, (idx, r) in enumerate(df.iterrows()):
        t = r.t_coarse; ans = None; ran = {}
        pre_t = r.t_swpre
        resc_t = r.get("satwarp__sw_rescue_t") if bool(r.get("satwarp__sw_rescue_ran") or 0) else None
        for s in steps:
            left = budget - t
            if s == "swpre":
                if left < MIN["satwarp"]:
                    continue
                t += min(pre_t, cap, left); ran["sw"] = "swpre"
                if acc["swpre"].loc[idx]:
                    ans = "swpre"; break
            elif s in ("rescue", "rescue_if_lg"):
                if resc_t is None or "sw" not in ran:
                    continue
                need = resc_t + MIN["v2"] + (MIN["lg"] if s == "rescue_if_lg" else 0.0)
                if left < need:
                    continue
                t += resc_t; ran["sw"] = "satwarp"; rescue_ran += 1
                if acc["satwarp"].loc[idx]:
                    ans = "satwarp"; break
            else:
                if left < MIN[s]:
                    if s == "lg":
                        lg_skipped += 1
                    continue
                t += r.get(f"t_{s}") if pd.notna(r.get(f"t_{s}")) else 0.0
                ran[s] = s
                if acc[s].loc[idx]:
                    ans = s; break
        if ans == "v2":
            demote = r.alt > v2max
            swc = ran.get("sw")
            if (swc and bool(r.get(f"{swc}_ok")) and pd.notna(r.get(f"{swc}_lat"))
                    and (r.get(f"{swc}__sw_inliers") or 0) >= contra and pd.notna(r.get("v2_lat"))):
                dy = (r["v2_lat"] - r[f"{swc}_lat"]) * 111320.0
                dx = (r["v2_lon"] - r[f"{swc}_lon"]) * 111320.0 * math.cos(math.radians(r["v2_lat"]))
                if math.hypot(dx, dy) > max(3 * r.sigma, 25.0):
                    demote = True
            if demote:
                ans = None
        if ans is None:
            okb = [c for c in ran.values() if bool(r.get(f"{c}_ok")) and pd.notna(r.get(f"{c}_lat"))]
            for a_, b_ in itertools.combinations(okb, 2):
                dy = (r[f"{a_}_lat"] - r[f"{b_}_lat"]) * 111320.0
                dx = (r[f"{a_}_lon"] - r[f"{b_}_lon"]) * 111320.0 * math.cos(math.radians(r[f"{a_}_lat"]))
                if math.hypot(dx, dy) <= max(3 * r.sigma, 25.0):
                    ans = a_; break
        if ans is not None:
            pts[i] = points([r[f"{ans}_ratio"]])[0]; used[i] = ans
    return pts, used, lg_skipped, rescue_ran


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--lg-gate", type=Path, default=ROOT / "weights/confidence_model_dense_lg_v5.json")
    ap.add_argument("--cap", type=float, default=12.0)
    a = ap.parse_args()
    df = add_pre_branch(pd.read_csv(a.bench))
    lg = json.loads(a.lg_gate.read_text())
    acc = {"swpre": fh.rule_gate(df, "swpre"), "satwarp": fh.rule_gate(df, "satwarp"),
           "lg": apply_lg(df, lg), "v2": df["v2_accept"].astype(bool)}
    low = (df.alt < 200).to_numpy()
    print(f"{a.bench}: {len(df)} frames; LightGlue gate {a.lg_gate.name}; satwarp cap {a.cap:g} s; budget 25 s\n")
    print("| Variant | Points | Answered | Wrong | Below 200 m | 200 m and above | LightGlue skipped (no time) | Rescue ran |")
    print("|---|---|---|---|---|---|---|---|")
    for name, steps in VARIANTS.items():
        p, used, sk, rr = simulate(df, acc, steps, cap=a.cap)
        n_ans = sum(u != "" for u in used)
        print(f"| {name} | {int(p.sum())} / {10 * len(df)} | {n_ans} | {int((p < 0).sum())} | {int(p[low].sum())} | "
              f"{int(p[~low].sum())} | {sk} | {rr} |")


if __name__ == "__main__":
    main()
