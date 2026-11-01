"""Single entry point: tile reference, simulate priors, build candidates and labels."""
import argparse
import hashlib
import json
from pathlib import Path
from geo_utils import load_metadata
from tile_satellite import create_tiles
from generate_csvs import generate_approx_locations, generate_candidates, generate_ground_truth


def parse_args():
    """Define dataset paths and explicit preprocessing/evaluation parameters."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--satellite-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--metadata", type=Path, help="Default: images-dir/metadata.csv")
    p.add_argument("--patch-m", type=float, default=800)
    p.add_argument("--stride-m", type=float, default=400)
    p.add_argument("--resolution-m", type=float, default=1.0,
                   help="Satellite output metres/pixel; default 1.0, not native resolution")
    p.add_argument("--crs", help="Local projected metre CRS; default UTM from reference centre")
    p.add_argument("--positive-threshold", type=float, default=0.5)
    p.add_argument("--min-valid-fraction", type=float, default=0.05)
    p.add_argument("--radius-m", type=float, default=5000)
    p.add_argument("--candidate-margin-m", type=float, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--image-width", type=int, default=320)
    p.add_argument("--image-height", type=int, default=256)
    p.add_argument("--preview-bands", type=int, nargs=3,
                   help="Optional 1-based RGB band indices; verify satellite band order first")
    p.add_argument("--preview-size", type=int, default=384)
    p.add_argument("--source-nodata", type=float,
                   help="Override source NoData ONLY if its value is known")
    p.add_argument("--max-tiles", type=int, default=10000,
                   help="Safety cap; raise explicitly after estimating disk usage")
    return p.parse_args()


def main():
    """Run all stages in order in a NEW output directory; never edit inputs."""
    args = parse_args()
    if args.radius_m <= 0 or args.candidate_margin_m < 0:
        raise ValueError("Radius must be positive; candidate margin must be nonnegative")
    if not 0 < args.positive_threshold <= 1:
        raise ValueError("Positive threshold must be in (0,1]")
    if min(args.image_width, args.image_height, args.preview_size, args.max_tiles) <= 0:
        raise ValueError("Image dimensions, preview size, and max-tiles must be positive")
    metadata_path = args.metadata or args.images_dir/"metadata.csv"
    metadata = load_metadata(metadata_path)
    for name in metadata.filename:
        image = args.images_dir/str(name)
        if not image.is_file():
            raise FileNotFoundError(image)
    if args.output_dir.resolve() == args.satellite_dir.resolve() or args.satellite_dir.resolve() in args.output_dir.resolve().parents:
        raise ValueError("Output directory must not be inside satellite-dir")
    # Refuse reuse to avoid stale patches and accidental overwrite of prior results.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    original_hash = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    manifest = create_tiles(args.satellite_dir, args.output_dir, args.patch_m, args.stride_m,
                            args.resolution_m, args.crs, args.min_valid_fraction,
                            args.preview_bands, args.preview_size, args.source_nodata,
                            max_tiles=args.max_tiles)
    approx = generate_approx_locations(metadata, args.output_dir/"approx_locations.csv",
                                       args.seed, args.radius_m)
    candidates = generate_candidates(approx, manifest, args.output_dir/"candidate_grids.csv",
                                      args.radius_m, args.candidate_margin_m)
    summary = generate_ground_truth(metadata, manifest, args.output_dir, candidates,
                                     args.positive_threshold, args.image_width, args.image_height)
    summary["retained_tiles"] = len(manifest["tiles"])
    summary["metadata_sha256"] = original_hash
    summary["metadata_unchanged"] = original_hash == hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    summary["config"] = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    (args.output_dir/"run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
