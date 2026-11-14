"""Assemble IIT_6621_midterm_submission.zip in the structure required by the mid-term guidelines.

    python scripts/make_midterm_zip.py --run runs/iit_6621_midterm --out IIT_6621_midterm_submission.zip

Harness outputs are copied byte-for-byte (unchanged). Refuses to run if a required file is missing.
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "midterm_package"
TEAM = ROOT / "submission"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="harness run folder (evaluate.py --out)")
    ap.add_argument("--out", type=Path, default=ROOT / "IIT_6621_midterm_submission.zip")
    ap.add_argument("--report", type=Path, default=PKG / "report" / "IIT_6621_midterm_design_note.pdf",
                    help="the design note PDF to submit")
    a = ap.parse_args()
    run = a.run if a.run.is_absolute() else ROOT / a.run
    entries = {
        "report/IIT_6621_midterm_design_note.pdf": a.report,
        "evidence/results.csv": run / "results.csv",
        "evidence/score.json": run / "score.json",
        "evidence/runtime_profile.csv": run / "runtime_profile.csv",
        "evidence/summary.json": run / "summary.json",
        "evidence/timing.csv": run / "timing.csv",
        "evidence/native_harness.py": ROOT / "scripts" / "native_harness.py",
        "evidence/ablation_study.csv": PKG / "evidence" / "ablation_study.csv",
        "evidence/failure_analysis.md": PKG / "evidence" / "failure_analysis.md",
        "evidence/reproduce.sh": PKG / "evidence" / "reproduce.sh",
        "container/Dockerfile": TEAM / "Dockerfile",
        "container/requirements.txt": TEAM / "requirements.txt",
        "container/gpu_check.py": TEAM / "gpu_check.py",
        "frozen/solution.tar": TEAM / "frozen" / "solution.tar",
        "frozen/image.tar": TEAM / "frozen" / "image.tar",
        "frozen/freeze.json": TEAM / "frozen" / "freeze.json",
        "DECLARATIONS.md": PKG / "DECLARATIONS.md",
    }
    missing = [f"{k} <- {v}" for k, v in entries.items() if not v.is_file()]
    if missing:
        sys.exit("missing:\n  " + "\n  ".join(missing))
    with zipfile.ZipFile(a.out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as z:
        for arc, src in entries.items():
            print(f"adding {arc} ({src.stat().st_size / 1e6:.1f} MB)", flush=True)
            z.write(src, arc)
    with zipfile.ZipFile(a.out) as z:
        bad = z.testzip()
        names = z.namelist()
    if bad:
        sys.exit(f"corrupt member: {bad}")
    print(f"{a.out}: {len(names)} files, {a.out.stat().st_size / 1e9:.2f} GB")
    h = hashlib.sha256()
    with open(a.out, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    print("sha256", h.hexdigest())


if __name__ == "__main__":
    main()
