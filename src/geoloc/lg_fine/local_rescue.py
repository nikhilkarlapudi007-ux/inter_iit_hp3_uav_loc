"""Bounded fitted-location refinement. No ground-truth inputs.

Four inliers authorize another verification, never acceptance. Seed scale
bounds may be wider than final fit bounds; final geometry remains strict.
"""
import math
from time import perf_counter
import numpy as np
import rasterio


def finite(*values):
    return all(v is not None and math.isfinite(float(v)) for v in values)


def apply_geometry(result, max_rotation=9.):
    result = dict(result)
    reasons = []
    if result['inliers'] < 7:
        reasons.append('inliers')
    if not finite(result.get('scale')) or not .84 <= result['scale'] <= 1.18:
        reasons.append('scale')
    if not finite(result.get('rot_deg')) or abs(result['rot_deg']) > max_rotation:
        reasons.append('rotation')
    if not finite(result.get('uav_r'), result.get('uav_c')):
        reasons.append('coordinate')
    result.update(ok=not reasons, geometry_reasons=reasons)
    return result


def candidate_record(result, tile, max_rotation=9., **metadata):
    result = apply_geometry(result, max_rotation)
    x = y = None
    if finite(result.get('uav_r'), result.get('uav_c')):
        x, y = map(float, rasterio.transform.xy(tile['transform'], result['uav_r'], result['uav_c']))
    score = result['inliers'] * 3.5 + result['cluster'] * 1.5 - .5 * (result['rmse'] or 0.)
    return dict(result, score=score, x=x, y=y, fitted_x=x, fitted_y=y, **metadata)


def select_seeds(verified, tiles, max_rotation=15., limit=2, radius_m=35., scale_range=(.84, 1.18)):
    eligible = [v for v in verified
                if v['grid_id'] in tiles and v['inliers'] >= 4
                and finite(v.get('scale'), v.get('rot_deg'), v.get('uav_r'), v.get('uav_c'))
                and scale_range[0] <= v['scale'] <= scale_range[1] and abs(v['rot_deg']) <= max_rotation]
    eligible.sort(key=lambda v: (v['inliers'], v['score']), reverse=True)
    chosen = []
    for v in eligible:
        x, y = rasterio.transform.xy(tiles[v['grid_id']]['transform'], v['uav_r'], v['uav_c'])
        if any(math.hypot(x-s['seed_x'], y-s['seed_y']) < radius_m for s in chosen):
            continue
        chosen.append(dict(v, seed_x=float(x), seed_y=float(y)))
        if len(chosen) >= limit:
            break
    return chosen


def query_window(bev, bev_up, mask_up, uav, up, window=512):
    h, w = bev.shape
    wh, ww = min(h, window), min(w, window)
    rs, cs = (h-wh)//2, (w-ww)//2
    # Use the directly projected upscaled BEV; preserve its coordinate convention.
    r0, r1 = round(rs*up), round((rs+wh)*up)
    c0, c1 = round(cs*up), round((cs+ww)*up)
    return (bev_up[r0:r1, c0:c1], mask_up[r0:r1, c0:c1],
            np.asarray(uav, dtype=float)-[cs, rs], (wh, ww))


def refine_candidates(verified, tiles, bev, bev_up, mask_up, uav, up,
                      alt, engine, budget, max_rotation=15., window=512,
                      max_seeds=2, estimate_s=0., seed_scale_range=(.84, 1.18), satellite_window=0):
    """Caller skips accepted queries. Append evidence; never overwrite old fits.

    Budget checks cannot preempt a running neural kernel. The caller must
    still return NO_MATCH if the overall hard deadline is exceeded.
    """
    started = perf_counter()
    seeds = select_seeds(verified, tiles, max_rotation, max_seeds, scale_range=seed_scale_range)
    info = dict(rescue_seeds=len(seeds), rescue_attempted=0, rescue_stopped=False)
    added = []
    if not seeds:
        return added, dict(info, rescue_s=perf_counter()-started)
    if not budget.can_start('verify', 2*estimate_s):
        return added, dict(info, rescue_stopped=True, rescue_s=perf_counter()-started)
    image, mask, local_uav, shape = query_window(bev, bev_up, mask_up, uav, up, window)
    before = perf_counter()
    query = engine.extract(image, mask)
    engine.sync()
    estimate_s = max(estimate_s, perf_counter()-before)
    for seed in seeds:
        if not budget.can_start('verify', estimate_s):
            info['rescue_stopped'] = True
            break
        tile = tiles[seed['grid_id']]
        origin = (int(round(seed['uav_r']-local_uav[1])), int(round(seed['uav_c']-local_uav[0])))
        before = perf_counter()
        result = engine.verify(query, local_uav, tile, origin, shape, up, satellite_window)
        engine.sync()
        estimate_s = max(estimate_s, perf_counter()-before)
        added.append(candidate_record(result, tile, max_rotation,
            source='local_rescue', grid_id=seed['grid_id'], alt=float(alt),
            candidate_rank=len(verified)+len(added)+1, completed_s=budget.elapsed,
            proposal_x=seed['seed_x'], proposal_y=seed['seed_y'],
            seed_candidate_rank=int(seed['candidate_rank']), seed_inliers=int(seed['inliers']),
            rescue_query_shape=list(shape)))
    info['rescue_attempted'] = len(added)
    return added, dict(info, rescue_s=perf_counter()-started)
