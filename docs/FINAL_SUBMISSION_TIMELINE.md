# Final submission: how long it will take (estimate, 25 Nov 2026)

How long the final submission will take, from the moment the evaluation map is released to the results file. The estimate is based on:
- the problem statement (`PS_guidelines/ideaforge HP3.pdf`, pages 4–10);
- the container spec (`team_kit/interface/SPEC.md`);
- our own measured timings (dev set, RTX 3050 laptop).

The exact final logistics are not out yet. **Nothing here was measured on a Jetson Orin NX.** Rows marked *estimate* are extrapolations; the basis of each is given.

## 1. What the problem statement fixes

| Item | Rule (PS / SPEC) |
|---|---|
| Reference map | about 100 × 100 km; Airbus optical, **6 bands, not orthorectified**; released **24–48 h before** the evaluation deadline |
| Advance window | preprocessing on **any hardware**; fully automatic, using code / weights / config frozen *before* the release; no manual steps or code changes after it. The organisers may re-run it |
| Blind images | given on the evaluation day. 16-bit thermal, 100–3000 m, day and night. **The number of images is not stated.** Our dev set had 500 |
| Run hardware | Jetson Orin NX 16 GB, 512 GB NVMe, **15 W mode**. Either the organisers run our container, or we run it on our own hardware of the same spec in front of them |
| Time limit | **30 s per image** (late counts as `no_match`). Container start-up is not timed but must finish within about 10 min (SPEC: "TBD") |
| What time is worth | not scored. It only breaks ties: (1) total latency of the blind run, (2) SSD storage, (3) preprocessing wall-clock time |

## 2. Phase 1: advance window (map release → container and artefacts ready)

| Step | Laptop (RTX 3050 4 GB, 7.3 GB RAM) | Workstation (large GPU, many cores, NVMe) | Basis |
|---|---|---|---|
| 1. Get the raw map (about **250 GB**) | depends on the link: about 35 min at 1 Gbit/s, about 5.5 h at 100 Mbit/s | same | dev raw input is 22 GB for about 890 km²; × 11.2 for 10 000 km² (*estimate*) |
| 2. Orthorectify from RPC (the map is "not orthorectified") | about 3–6 h (*estimate*) | about 1–2 h (*estimate*) | **not implemented yet.** `build_mosaic` has no RPC path. GDAL RPC warp, I/O-bound |
| 3. Our preprocessing (`geolocate.py prepare`): 1 m and 0.5 m mosaics with overviews, CFOG caches at 2 / 4 / 8 / 16 m, Swin and DINOv2 window indices, tile grid | **about 16 h** | **about 3–5 h** (*estimate*) | dev measured about 1.4 h in total: about 35 min for mosaics and CFOG, Swin index 27 min, DINOv2 index 21 min, pyramid 2 min. × 11.2 gives about 16 h on the laptop. The indices (about 60 % of it) are GPU-bound and about 5–10× faster on a large GPU; the mosaic and CFOG part is about 2–3× faster |
| 4. Freeze and transfer: hash and tar the about **75 GB** of artefacts, `docker save`, copy to the Jetson NVMe | about 1 h | about 0.5–1 h | 75 GB at about 110 MB/s (gigabit) is about 12 min per copy, plus hashing |
| 5. Start-up smoke test on the Jetson (load the models, a few frames) | about 15–30 min | same | |
| **Total, without the download** | **about 20–23 h, and it does not fit on the laptop's disk** | **about 5–9 h** | |

**The laptop cannot do this as it is.**
- It has 46 GB free on D: and 35 GB on C:, but the job needs about 250 GB of raw input, about 75 GB of artefacts, and temporary space.
- With 7.3 GB of RAM, the mosaic steps for a region 11× larger are also a risk.
- Even with an external drive, about 20 h leaves almost no margin if the window is only 24 h.

**Use a workstation** (or a cloud GPU machine) for the advance window. The problem statement allows any hardware, and preprocessing time only breaks ties.

## 3. Phase 2: evaluation day (blind images → results file)

The pipeline is time-boxed: every stage stops at the 25 s per-image budget. So the time per image is bounded whatever the hardware. On slower hardware it costs accuracy, not time.

| Hardware | Time per image | 500 images | 1000 images | Basis |
|---|---|---|---|---|
| Laptop, native (how we "emulated" the midterm) | mean 11.1 s (median 6.1 s, max 25.6 s) | **about 1.5 h** | about 3.1 h | v6b, Set A + B and the held-out run, measured |
| Jetson Orin NX at 15 W, current code | about 15–25 s (*estimate*): most frames hit the 25 s budget, and accuracy drops | **about 2–3.5 h** | about 4–7 h | the Orin at 15 W is expected to be about 3–5× slower than the laptop GPU (FINAL_PLAN, unmeasured). The coarse search alone (about 4 s on the laptop) would take about 12–20 s |
| Jetson after optimisation (TensorRT FP16 for SuperPoint / LightGlue, budgets retuned on the Orin) | about 10–15 s (*target*) | about 1.5–2 h | about 3–4 h | IMPLEMENTATION_PLAN C4 target: p95 under 22 s |
| Worst case (every image at the 30 s limit) | 30 s | 4.2 h | 8.3 h | upper bound |

Plus:
- **Container start-up:** under 1 min on the laptop (midterm: 24 s). On the Jetson, up to about 10 min if TensorRT engines are built at start-up.
- **Writing and validating the output CSV:** minutes.

**The midterm emulation is not representative.**
- At the midterm we ran the frozen solution natively on the laptop with the kit's harness logic (`scripts/native_harness.py`). Running the arm64 image under QEMU made every image exceed 30 s.
- If the final again accepts a native run on "hardware conforming to the same specs", we need a real Orin NX. An x86 laptop is not that hardware.

## 4. End to end

| | Workstation for the advance window + Jetson on the day | Laptop only (if it had the disk) |
|---|---|---|
| Map release → ready to evaluate | about 5–9 h + download | about 20–23 h + download |
| Blind run, 500 images | about 2–3.5 h on the Orin (current code), about 1.5–2 h optimised | about 1.5 h (not the target hardware) |
| Blind run, 1000 images | about 4–7 h (current), about 3–4 h optimised | about 3.1 h |

Both versions fit inside a 24–48 h window **only with a workstation**. They also depend on the preprocessing already handling the real map format (6 bands, RPC) before the release. No code may change after the map is out.

## 4a. Our dev reference is a different product from the final map

Checked 25 Nov 2026 from `dataset/268234921/BAND_META.txt`, `dataset/268234931/BAND_META.txt` and the GeoTIFF headers:

| | Dev reference (both scenes) | Final reference (PS) |
|---|---|---|
| Satellite / sensor | CartoSat-3, PAN (NRSC), passes of 8 Feb 2025 | Airbus optical |
| Bands | 1 (panchromatic), uint16, 11-bit | 6 spectral bands |
| Processing level | **`ProcessingLevel=ORTHORECTIFIED`**, `DEMCorrection=True` with `DEMSource=CDEM10`, `GeoAccuracyLevel=IMPROVED_REF` | **"not orthorectified"** |
| Georeferencing | map-projected GeoTIFF, UTM 43N (EPSG:32643), 0.28 m pixels, no RPCs needed | presumably sensor geometry with RPCs (to be confirmed) |
| Size | 74 680 × 78 339 px each, about 11 GB each, about 21 × 22 km each | about 100 × 100 km |

So everything we have built and measured ran on an **orthorectified, single-band** map. The real map needs two steps we have never run:
- RPC orthorectification, with a DEM, because the PS supplies none;
- a choice of band or band combination.

Both must be built and frozen before the release. It is worth asking the organisers on Discord exactly which Airbus product will be supplied: processing level, RPC files, band order.

## 5. What would shorten or de-risk this

The same items are in [SUGGESTIONS.md](SUGGESTIONS.md), section 3.

1. **Get a Jetson Orin NX** and run the dev set at 15 W. Every evaluation-day number above is an estimate until then. The current 25 s budget was tuned for a GPU about 3–5× faster.
2. **Line up a workstation, or a cloud GPU, plus about 500 GB of disk** for the advance window.
3. **Make the ingest step handle the real map format:**
   - RPC orthorectification;
   - 6-band input (today `build_mosaic` averages bands 1–3, which for 6-band Airbus data may be deep-blue / blue / green rather than a luminance).
4. **Rehearse preprocessing at full scale** (IMPLEMENTATION_PLAN D2): tile the dev mosaic to about 11× its area, run the frozen `code/preprocess` on the chosen machine, and record the time and disk use.
5. **Make preprocessing resumable**, so a crash in a 5–16 h build does not restart from zero.
