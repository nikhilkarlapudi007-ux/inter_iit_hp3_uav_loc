"""Kit fine search (``hp3_midterm_team/hp3_fine_search/evaluate_fine_search.py``):
``timed``, ``coordinate`` and ``run_query`` copied verbatim except the three lines
marked ``HP3-INTEGRATION``:
 (1) the tile centre (grid convergence) comes from the in-memory tile provider,
 (2) the calibrated camera (yaw/pitch/roll bias, altitude scale) is used for the BEV,
 (3) tiles are fetched by grid id from the provider instead of a prepared cache file.
Search never reads ground truth.
"""
from contextlib import contextmanager
import math
from time import perf_counter
from types import SimpleNamespace
import cv2
import numpy as np
import rasterio
from pyproj import Proj, Transformer
from windowed_fft import templates, full_origin
from local_rescue import candidate_record, refine_candidates, finite
from fine_core import Budget, fft_peaks, allocate, rank_hypotheses, accept
from fine_engine import rectify_thermal_to_bev_locked, extract_structural_channels


def calibrated(row, args):
    """Camera boresight calibration (weights/camera_calibration.json), same sign convention
    as src/geoloc/localizer.py: angles are added to the supplied attitude."""
    d = row._asdict()
    d.update(yaw=row.yaw + args.yaw_bias_deg, pitch=row.pitch + args.pitch_bias_deg,
             roll=row.roll + args.roll_bias_deg)
    return SimpleNamespace(**d)


@contextmanager
def timed(times,label,engine):
    engine.sync(); start=perf_counter()
    try: yield
    finally:
        engine.sync(); times[label]=times.get(label,0.)+perf_counter()-start


def coordinate(tile,r,c):
    x,y=rasterio.transform.xy(tile['transform'],r,c)
    return float(x),float(y)


def run_query(row,candidates,args,engine,cache,crs):
    """Search never reads ground truth. Returns all proposals/attempts for later offline scoring."""
    engine.reset_query(); budget=Budget(args.fine_budget_s,args.margin_s,args.verification_reserve_s)
    times={}; diagnostics=dict(extra_candidates=0,extra_attempted=0,name=row.filename,status='NO_MATCH',exit_reason='',proposal_stopped=False,verification_stopped=False,
                              rescue_seeds=0,rescue_attempted=0,rescue_stopped=False,rescue_s=0.)
    learned=[]; fft_props=[]; verified=[]; allocated=[]
    try:
        with timed(times,'rectification_s',engine):
            raw=cv2.imread(str(args.images_dir/row.filename),cv2.IMREAD_UNCHANGED)
            if raw is None: raise ValueError('Unreadable thermal image')
            if raw.ndim==3: raw=raw[:,:,0]
            # Reference tile centre is available without ground truth or an approximate-location CSV.
            # HP3-INTEGRATION (1): tiles are cut from the mosaic in memory; centre from the provider.
            cx,cy=cache.center(candidates.iloc[0].grid_id)
            lon,lat=Transformer.from_crs(crs,4326,always_xy=True).transform(cx,cy)
            convergence=Proj(crs).get_factors(lon,lat).meridian_convergence
            up=2. if row.alt<220 else 1.
            bev,mask,bev_up,mask_up,(north,east,res)=rectify_thermal_to_bev_locked(raw,calibrated(row,args),target_res_m=1.,upscale=up,alt_scale=args.alt_scale,grid_conv_deg=convergence)  # HP3-INTEGRATION (2)
            uav=(-east/res,north/res); qshape=bev.shape
            structural=extract_structural_channels(bev,mask)
        if not budget.can_start('proposal'): raise TimeoutError('budget_before_features')
        with timed(times,'query_features_s',engine):
            if args.share_query_features and up>1.01:
                query_up=engine.extract(bev_up,mask_up)
                query=dict(query_up)
                query['keypoints']=query_up['keypoints']/up
                query['image_size']=query_up['image_size']/up
            else:
                query=engine.extract(bev,mask)
                query_up=engine.extract(bev_up,mask_up) if up>1.01 else query
        diagnostics.update(query_keypoints=int(query['keypoints'].shape[1]),verification_keypoints=int(query_up['keypoints'].shape[1]),bev_h=qshape[0],bev_w=qshape[1])
        qffts={}
        for item in candidates.itertuples(index=False):
            if not budget.can_start('proposal'):
                diagnostics['proposal_stopped']=True; break
            with timed(times,'reference_load_s',engine): tile=cache.get(item.grid_id)  # HP3-INTEGRATION (3)
            if not budget.can_start('proposal'):
                diagnostics['proposal_stopped']=True; break
            if args.source!='fft':
                with timed(times,'learned_proposals_s',engine):
                    props=engine.proposals(query,tile,qshape,args.clip_origins)
                for count,r,c in props:
                    x,y=coordinate(tile,r+uav[1],c+uav[0])
                    learned.append(dict(source='learned',raw_score=count,grid_id=item.grid_id,tile=tile,r=r,c=c,x=x,y=y))
            if args.source!='learned' and budget.can_start('proposal'):
                with timed(times,'fft_proposals_s',engine):
                    shape=tile['fft']['shape']
                    if shape not in qffts:
                        qffts[shape] = templates(structural, mask, shape, args.fft_window_size_m)
                    for wr, wc, spectrum in qffts[shape]:
                        if args.fft_window_size_m and not budget.can_start('proposal'):
                            diagnostics['proposal_stopped'] = True
                            break
                        for psr, value, pr, pc in fft_peaks(tile['fft'], spectrum):
                            r, c = full_origin(pr, pc, wr, wc)
                            x, y = coordinate(tile, r + uav[1], c + uav[0])
                            fft_props.append(dict(source='fft', raw_score=psr, correlation=value,
                                grid_id=item.grid_id, tile=tile, r=r, c=c, x=x, y=y,
                                fft_window_row=wr, fft_window_col=wc))
            elif args.source!='learned': diagnostics['proposal_stopped']=True
        learned.sort(key=lambda p:p['raw_score'],reverse=True); fft_props.sort(key=lambda p:p['raw_score'],reverse=True)
        allocated=allocate(learned,fft_props,args.learned_budget,args.fft_budget,interleave=not args.learned_first)
        longest=0.
        def verify_proposal(p, phase):
            nonlocal longest
            if not budget.can_start('verify', longest):
                return False
            before=perf_counter()
            with timed(times,'verification_s',engine):
                result=engine.verify(query_up,uav,p['tile'],(p['r'],p['c']),qshape,up,args.window_size_m)
            longest=max(longest,perf_counter()-before)
            verified.append(candidate_record(result,p['tile'],args.max_rotation_deg,
                                 source=p['source'],verification_pass=phase,grid_id=p['grid_id'],alt=float(row.alt),
                                 fft_window_row=p.get('fft_window_row'),fft_window_col=p.get('fft_window_col'),
                                 candidate_rank=len(verified)+1,completed_s=budget.elapsed,proposal_x=p['x'],proposal_y=p['y']))
            return True

        for p in allocated:
            if not verify_proposal(p, 'first'):
                diagnostics['verification_stopped'] = True
                break
        ranked=rank_hypotheses(verified,args.hypothesis_radius_m)
        best=ranked[0] if ranked else None; second=ranked[1] if len(ranked)>1 else None
        accepted=accept(best,second,args.gate,args.min_inliers)
        if args.local_rescue and not accepted:
            tiles={p['grid_id']:p['tile'] for p in allocated}
            rescued,rescue_info=refine_candidates(
                verified,tiles,bev,bev_up,mask_up,uav,up,row.alt,engine,budget,
                max_rotation=args.max_rotation_deg,window=args.rescue_query_window,
                max_seeds=args.rescue_seeds,estimate_s=longest,seed_scale_range=args.rescue_seed_scale_range, satellite_window=args.rescue_satellite_window_m)
            verified.extend(rescued); diagnostics.update(rescue_info)
            ranked=rank_hypotheses(verified,args.hypothesis_radius_m)
            best=ranked[0] if ranked else None; second=ranked[1] if len(ranked)>1 else None
            accepted=accept(best,second,args.gate,args.min_inliers)
        if args.extra_verifications and not accepted:
            # Spend more time on distinct locations excluded by the original quota.
            def new_location(proposal):
                return all(math.hypot(proposal['x'] - prior['x'], proposal['y'] - prior['y']) >= 35
                           for prior in allocated)

            learned_extra = [p for p in learned if new_location(p)]
            fft_extra = [p for p in fft_props if new_location(p)]
            extra = allocate(learned_extra, fft_extra, (args.extra_verifications + 1) // 2,
                             args.extra_verifications // 2, interleave=not args.learned_first)
            diagnostics['extra_candidates'] = len(extra)
            for p in extra:
                if not verify_proposal(p, 'overflow'):
                    diagnostics['verification_stopped'] = True
                    break
                diagnostics['extra_attempted'] += 1
                allocated.append(p)
            ranked = rank_hypotheses(verified, args.hypothesis_radius_m)
            best = ranked[0] if ranked else None
            second = ranked[1] if len(ranked) > 1 else None
            accepted = accept(best, second, args.gate, args.min_inliers)
        if best:
            diagnostics.update({k:v for k,v in best.items() if k not in ('sources','support_tiles')})
            diagnostics.update(sources='+'.join(sorted(best['sources'])),valid_alternatives=len(ranked)-1,
                               ratio=best['score']/max(second['score'] if second else 0.,1.),
                               runner_up_ratio=best['score']/max(second['score'],1.) if second else None)
            lon,lat=Transformer.from_crs(crs,4326,always_xy=True).transform(best['x'],best['y'])
            diagnostics.update(pred_lat=lat,pred_lon=lon)
        engine.sync()
        diagnostics['status']='MATCH' if accepted and not budget.late else 'NO_MATCH'
        diagnostics['exit_reason']='deadline' if budget.late else ('accepted' if accepted else ('gate_rejected' if best else 'no_valid_fit'))
    except (ValueError,TimeoutError) as exc:
        diagnostics['exit_reason']=f'{type(exc).__name__}: {exc}'
    finally:
        engine.sync()
        diagnostics.update(times)
        diagnostics.update(wall_runtime_s=budget.elapsed,hard_timeout=budget.late,crop_cache_hits=engine.crop_cache_hits,
                           learned_proposals=len(learned),fft_proposals=len(fft_props),allocated=len(allocated),attempted=len(verified),
                           learned_attempted=sum(v['source']=='learned' for v in verified),fft_attempted=sum(v['source']=='fft' for v in verified))
        if diagnostics['hard_timeout']: diagnostics.update(status='NO_MATCH',exit_reason='deadline')
    return diagnostics,verified,learned+fft_props,allocated
