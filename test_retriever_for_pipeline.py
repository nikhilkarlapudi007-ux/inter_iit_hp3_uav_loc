"""Verification & Test Script for SwinRetriever Coarse Retrieval Module.

Run this script to verify that SwinRetriever works out-of-the-box and accurately
retrieves the ground truth satellite tile for a UAV thermal flight frame.

Usage:
    python test_retriever_for_pipeline.py
"""

import os
import time
import cv2
import numpy as np
import pandas as pd
import torch

from src.utils.geo import latlon_to_utm
from src.preprocessing.camera import undistort_thermal_image
from src.preprocessing.thermal import normalize_thermal_uint16, apply_clahe
from src.preprocessing.satellite import SatelliteExtractor
from src.retrieval.tiling import CandidateGridGenerator
from src.retrieval.swin_retriever import SwinRetriever


def test_retriever():
    print("=" * 70)
    print("TESTING SWIN-TINY RETRIEVER MODULE FOR PIPELINE INTEGRATION")
    print("=" * 70)

    # 1. Paths
    sat_path = "reference/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"
    csv_path = "reference/dahiser/d1/images/metadata.csv"
    img_dir = "reference/dahiser/d1/images"

    if not os.path.exists(sat_path) or not os.path.exists(csv_path):
        print(f"[!] Reference data missing. Please ensure '{sat_path}' exists.")
        return

    # 2. Initialize Retriever & Satellite Extractor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Initializing SwinRetriever on device: {device}")
    retriever = SwinRetriever(device=device)
    sat = SatelliteExtractor(sat_path)
    grid_gen = CandidateGridGenerator(sat, overlap=0.35)

    # 3. Pick a test flight sample (Sample 15, high/mid altitude)
    df = pd.read_csv(csv_path)
    # Pick a sample around 150m or 300m
    test_sample = df[df["alt"] >= 150].iloc[0].to_dict()
    print(f"\n[*] Testing Sample: {test_sample['filename']}")
    print(f"    Altitude: {test_sample['alt']:.1f} m | Cam fx: {test_sample['cam_fx']:.1f} px")

    # 4. Thermal Preprocessing
    raw_th = cv2.imread(os.path.join(img_dir, test_sample["filename"]), cv2.IMREAD_UNCHANGED)
    undist_th, _ = undistort_thermal_image(raw_th, test_sample)
    th_norm = normalize_thermal_uint16(undist_th)
    th_clahe = apply_clahe(th_norm)

    # 5. Generate Candidate Grid (search radius = 600m)
    t0 = time.time()
    candidates = grid_gen.generate_candidate_tiles(
        lat_sc=test_sample["lat_sc"],
        lon_sc=test_sample["lon_sc"],
        altitude_m=test_sample["alt"],
        cam_fx=test_sample["cam_fx"],
        max_search_radius_m=600.0
    )
    print(f"[*] Generated {len(candidates)} candidate tiles (tile size: {candidates[0].width_m:.1f} m)")

    # 6. Extract candidate crops (bands 4,3,2,6: includes NIR Band 6)
    gt_x, gt_y = latlon_to_utm(test_sample["lat_gtruth"], test_sample["lon_gtruth"], crs=str(sat.crs))
    target_idx = int(np.argmin([np.sqrt((t.center_utm[0] - gt_x)**2 + (t.center_utm[1] - gt_y)**2) for t in candidates]))
    total_rot = -(float(test_sample.get("yaw", 0.0)) - 90.0)
    gsd = test_sample["alt"] / test_sample["cam_fx"]

    candidate_crops = []
    for t in candidates:
        crop_4ch, _ = sat.crop_window_utm(t.center_utm[0], t.center_utm[1], t.width_m, t.height_m, bands=(4, 3, 2, 6))
        rot_crop = sat.scale_and_rotate_satellite_tile(crop_4ch, gsd, rotation_deg=total_rot)
        candidate_crops.append(rot_crop)

    # 7. Perform Coarse Retrieval
    t_retrieval_start = time.time()
    ranked_candidates = retriever.rank_candidate_tiles(
        query_img=th_clahe,
        candidate_tile_imgs=candidate_crops,
        top_k=5
    )
    retrieval_ms = (time.time() - t_retrieval_start) * 1000.0

    print(f"\n[+] Coarse Retrieval Finished in: {retrieval_ms:.1f} ms")
    print(f"{'Rank':<6} | {'Tile Index':<12} | {'Cosine Sim':<12} | {'Is Ground Truth?'}")
    print("-" * 55)

    gt_found_in_top5 = False
    for r, (tile_idx, sim) in enumerate(ranked_candidates, 1):
        is_gt = (tile_idx == target_idx)
        if is_gt:
            gt_found_in_top5 = True
        print(f"#{r:<5} | Tile {tile_idx:<7} | {sim:10.4f} | {'★ TRUE MATCH ★' if is_gt else 'No'}")

    print("-" * 55)
    if gt_found_in_top5:
        print("[SUCCESS] Ground truth tile is in TOP-5 candidates! Ready for LightGlue.")
    else:
        # Check actual rank
        tile_descs = retriever.extract_batch_descriptors(candidate_crops)
        q_desc = retriever.extract_descriptor(th_clahe)
        all_sims = np.dot(tile_descs, q_desc)
        actual_rank = int(np.where(np.argsort(-all_sims) == target_idx)[0][0]) + 1
        print(f"[INFO] Ground truth tile rank: #{actual_rank} out of {len(candidates)} candidates.")

    print("=" * 70)


if __name__ == "__main__":
    test_retriever()

