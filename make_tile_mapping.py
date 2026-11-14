#!/usr/bin/env python3
"""
Build the shared drone-image -> 10 satellite-tile mapping used by every experiment.

For each drone image (row of metadata.csv) it writes 10 tiles:
  * 7 "near" tiles : ONE anchor tile that contains the ground-truth coordinate (the one with the largest
                     margin to its edges) + the 6 tiles whose centres are closest to a search centre that is
                     the ground truth shifted by a random offset (simulates an imperfect retriever).
  * 3 "random" tiles: drawn uniformly from ALL tiles of the reference catalogue (not the 7 near ones, and by
                     default not tiles containing the ground-truth point, so they are true distractors).

Everything is deterministic: seeding uses sha256(seed|tag|filename), tiles are processed in sorted order, and
the CSV is written with fixed formatting. Run it ONCE, share tile_mapping_10.csv (and its .json), and have
everyone load that file instead of regenerating. `--verify` re-checks a given CSV against the tiles and
prints its sha256 so you can confirm you all hold the same file.

DEV ONLY: it uses ground-truth coordinates. Never use it in the final blind evaluation.
"""
import argparse, hashlib, json, math, random, sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

N_NEAR, N_RAND = 7, 3


def _rng(seed, tag, filename):
    h = hashlib.sha256(("%s|%s|%s" % (seed, tag, filename)).encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_catalogue(root):
    """All reference tiles: (grid_id, relative tile_path, bounds, crs). Known grid_ids come from
    candidate_grids.csv / ground_truth.csv; any extra .tif under tiles/ gets grid_id = file stem."""
    pairs = {}
    for name in ("candidate_grids.csv", "ground_truth.csv"):
        p = root / name
        if p.exists():
            df = pd.read_csv(p, usecols=lambda c: c in ("grid_id", "tile_path")).dropna().drop_duplicates()
            for g, t in zip(df["grid_id"], df["tile_path"]):
                pairs.setdefault(str(t).replace("\\", "/"), str(g))
    tdir = root / "tiles"
    if tdir.exists():
        for p in sorted(tdir.rglob("*.tif*")):
            rel = p.relative_to(root).as_posix()
            if rel not in pairs and "mask" not in p.stem.lower():
                pairs[rel] = p.stem
    cat, crs_set = [], set()
    for rel in sorted(pairs, key=lambda r: (pairs[r], r)):
        fp = root / rel
        if not fp.exists():
            print("WARNING: listed tile not found on disk, skipped:", rel, file=sys.stderr)
            continue
        with rasterio.open(fp) as ds:
            b = ds.bounds
            cat.append(dict(grid_id=pairs[rel], tile_path=rel, left=b.left, bottom=b.bottom,
                            right=b.right, top=b.top))
            crs_set.add(str(ds.crs))
    if not cat:
        raise SystemExit("No tiles found under %s" % root)
    if len(crs_set) != 1:
        raise SystemExit("Tiles use several CRSs %s; reproject first." % sorted(crs_set))
    return cat, crs_set.pop()


def _contains(t, x, y):
    return t["left"] <= x <= t["right"] and t["bottom"] <= y <= t["top"]


def _margin(t, x, y):
    return min(x - t["left"], t["right"] - x, y - t["bottom"], t["top"] - y)


def _centre_d2(t, x, y):
    return ((t["left"] + t["right"]) / 2 - x) ** 2 + ((t["bottom"] + t["top"]) / 2 - y) ** 2


def _overlap(t, x, y, half):
    ix = max(0.0, min(t["right"], x + half) - max(t["left"], x - half))
    iy = max(0.0, min(t["top"], y + half) - max(t["bottom"], y - half))
    return ix * iy / (2 * half) ** 2


def pick_for_image(fname, tx, ty, cat, args):
    containing = [i for i, t in enumerate(cat) if _contains(t, tx, ty)]
    if not containing:
        return None
    anchor = max(containing, key=lambda i: (_margin(cat[i], tx, ty), -_centre_d2(cat[i], tx, ty), -i))
    ro = _rng(args.seed, "offset", fname)
    r = math.sqrt(args.offset_min ** 2 + ro.random() * (args.offset_max ** 2 - args.offset_min ** 2))
    ang = ro.random() * 2 * math.pi
    sx, sy = tx + r * math.sin(ang), ty + r * math.cos(ang)              # simulated retrieval centre
    others = sorted((i for i in range(len(cat)) if i != anchor), key=lambda i: (_centre_d2(cat[i], sx, sy), i))
    near = [anchor] + others[:N_NEAR - 1]
    near_set = set(near)
    pool = [i for i in range(len(cat)) if i not in near_set and (args.allow_random_hits or i not in containing)]
    rr = _rng(args.seed, "random", fname)
    rand = rr.sample(pool, min(N_RAND, len(pool)))
    order = [(i, "near") for i in near] + [(i, "random") for i in rand]
    _rng(args.seed, "order", fname).shuffle(order)                        # position must not reveal the role
    return anchor, order, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="retrieval run dir (has tiles/, candidate_grids.csv, ...)")
    ap.add_argument("--images-dir", required=True, help="dir with metadata.csv")
    ap.add_argument("--metadata", default=None)
    ap.add_argument("--out", default=None, help="default: <root>/tile_mapping_10.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offset-min", type=float, default=0.0, help="metres")
    ap.add_argument("--offset-max", type=float, default=500.0, help="metres")
    ap.add_argument("--allow-random-hits", action="store_true",
                    help="allow random tiles that happen to contain the ground-truth point")
    ap.add_argument("--verify", action="store_true", help="only check an existing CSV and print its sha256")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "tile_mapping_10.csv"
    meta_path = Path(args.metadata) if args.metadata else Path(args.images_dir) / "metadata.csv"
    meta = pd.read_csv(meta_path)
    cat, crs = build_catalogue(root)
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    gid_path = {(c["grid_id"], c["tile_path"]): c for c in cat}

    if args.verify:
        m = pd.read_csv(out)
        bad = []
        truth = meta.set_index("filename")
        for f, g in m.groupby("filename"):
            tx, ty = to_map.transform(float(truth.loc[f, "lon_gtruth"]), float(truth.loc[f, "lat_gtruth"]))
            roles = g["role"].tolist()
            ok = (len(g) == 10 and g["grid_id"].is_unique and roles.count("near") == N_NEAR
                  and roles.count("random") == N_RAND)
            has = any(_contains(gid_path[(r.grid_id, r.tile_path)], tx, ty) for r in g.itertuples() if r.role == "near")
            if not (ok and has):
                bad.append(f)
        print("images in mapping: %d | invalid: %d | sha256: %s" % (m["filename"].nunique(), len(bad), sha256_file(out)))
        sys.exit(1 if bad else 0)

    rows, skipped = [], []
    for f, lat, lon, alt, fx in zip(meta["filename"], meta["lat_gtruth"], meta["lon_gtruth"], meta["alt"], meta["cam_fx"]):
        tx, ty = to_map.transform(float(lon), float(lat))
        res = pick_for_image(f, tx, ty, cat, args)
        if res is None:
            skipped.append(f)
            continue
        anchor, order, offset_m = res
        half = max(50.0, 205.0 * max(float(alt), 100.0) / float(fx))
        for rank, (i, role) in enumerate(order, 1):
            t = cat[i]
            rows.append(dict(filename=f, rank=rank, grid_id=t["grid_id"], tile_path=t["tile_path"], role=role,
                             is_anchor=int(i == anchor), contains_truth=int(_contains(t, tx, ty)),
                             dist_to_truth_m=round(math.sqrt(_centre_d2(t, tx, ty)), 1),
                             footprint_overlap=round(_overlap(t, tx, ty, half), 3)))
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    meta_out = dict(csv=out.name, sha256=sha256_file(out), seed=args.seed, offset_min_m=args.offset_min,
                    offset_max_m=args.offset_max, allow_random_hits=args.allow_random_hits,
                    n_images=int(df["filename"].nunique()), n_tiles_in_catalogue=len(cat), crs=crs,
                    skipped_no_tile_contains_truth=skipped)
    with open(out.with_suffix(".json"), "w") as fh:
        json.dump(meta_out, fh, indent=2)
    print("wrote %s: %d images x 10 tiles | catalogue %d tiles | skipped (truth outside reference): %d" % (
        out, meta_out["n_images"], len(cat), len(skipped)))
    print("sha256 %s" % meta_out["sha256"])


if __name__ == "__main__":
    main()
