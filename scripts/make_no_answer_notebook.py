"""
Build notebooks/no_answer_gallery.ipynb from the output of scripts/no_answer_gallery.py (laptop, no GPU, no map).
One cell per UAV frame: a heading, the candidate table and the picture UAV | candidates | truth,
stored as cell output so the notebook shows everything on GitHub without running it.

    python scripts/make_no_answer_notebook.py ../hpc_results/runs/<NAME> [--out notebooks/no_answer_gallery.ipynb]
"""
from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _f(v, fmt="{:.0f}", none="-"):
    return none if v is None else fmt.format(v)


def frame_html(i: int, n: int, fr: dict) -> str:
    truth = (f"truth is candidate <b>#{fr['truth_cand_rank']}</b>" if fr.get("truth_cand_rank")
             else f"truth <b>not in the candidate list</b> (nearest candidate {_f(fr.get('nearest_cand_m'))} m away)")
    head = (f"<h3>{i}/{n} &nbsp; {html.escape(fr['filename'])}</h3>"
            f"<p>altitude <b>{fr['alt']:.0f} m</b> &nbsp;|&nbsp; sigma {_f(fr.get('sigma'), '{:.1f}')} m &nbsp;|&nbsp; "
            f"{fr['n_candidates']} candidates, {fr['n_checked']} checked &nbsp;|&nbsp; {truth} &nbsp;|&nbsp; "
            f"best inliers at truth {_f(fr.get('truth_fit_inliers'))}, best elsewhere {_f(fr.get('rival_inliers'))}</p>")
    rows = "".join(
        f"<tr><td>#{c['rank']}</td><td>{html.escape(c['source'])}</td><td>{_f(c['score'], '{:.3f}')}</td>"
        f"<td>{_f(c['dist_to_truth_m'])}</td><td>{'yes' if c['checked'] else 'no'}</td><td>{_f(c['inliers'])}</td></tr>"
        for c in fr["candidates"])
    table = ("<table><tr><th>rank</th><th>source</th><th>score</th><th>m from truth</th><th>checked</th>"
             f"<th>inliers</th></tr>{rows}</table>")
    err = f"<p><b>panel error:</b> {html.escape(fr['error'])}</p>" if fr.get("error") else ""
    return head + table + err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gallery", type=Path, help="folder written by no_answer_gallery.py")
    ap.add_argument("--out", type=Path, default=ROOT / "notebooks/no_answer_gallery.ipynb")
    a = ap.parse_args()
    data = json.loads((a.gallery / "candidates.json").read_text())
    frames = data["frames"]

    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    cells = [md("# Frames with no answer: UAV frame vs. retrieved candidates\n\n"
                f"Runs: {', '.join('`' + Path(p).parent.name + '`' for p in data['runs'])}  \n"
                f"**{len(frames)} frames** were not answered (sorted by altitude).\n\n"
                "Each cell below = one UAV frame. Picture: the UAV thermal frame, then the satellite rendered as the "
                "camera would see it at each of the top candidates (in the order the pipeline checked them), then "
                "the satellite at the true position for reference. **Green title = candidate within the 'truth found' "
                "radius.** Table: candidate source (`dense` = coarse search peak, `swin` = learned retrieval), score, "
                "distance from the truth, whether satwarp checked it, and the inliers it found there.\n")]
    for i, fr in enumerate(frames, 1):
        outs = [{"output_type": "display_data", "metadata": {}, "data": {"text/html": frame_html(i, len(frames), fr)}}]
        if fr.get("panel") and (a.gallery / fr["panel"]).exists():
            b64 = base64.b64encode((a.gallery / fr["panel"]).read_bytes()).decode()
            outs.append({"output_type": "display_data", "metadata": {}, "data": {"image/jpeg" if fr["panel"].endswith(".jpg") else "image/png": b64, "text/plain": ["<Figure>"]}})
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": outs,
                      "source": [f"# frame {i}/{len(frames)}: {fr['filename']}  (alt {fr['alt']:.0f} m)"]})
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {a.out} ({len(frames)} frame cells, {a.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
