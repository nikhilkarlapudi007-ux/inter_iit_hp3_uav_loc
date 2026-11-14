"""Numerical and raster routines for ten-tile fine search; no neural runtime required."""
from dataclasses import dataclass
from time import perf_counter
import math
import cv2
import numpy as np
from scipy import fft


@dataclass
class Budget:
    hard_s: float = 25.0
    margin_s: float = 1.0
    reserve_s: float = 6.0
    clock: object = perf_counter

    def __post_init__(self):
        if not (0 < self.margin_s < self.hard_s and 0 <= self.reserve_s < self.hard_s-self.margin_s):
            raise ValueError('Invalid query budget, margin, or verification reserve')
        self.start = self.clock()

    @property
    def elapsed(self):
        return self.clock() - self.start

    def can_start(self, stage='verify', estimate_s=0.0):
        limit = self.hard_s - self.margin_s - (self.reserve_s if stage == 'proposal' else 0)
        return self.elapsed + max(estimate_s, 0) < limit

    @property
    def late(self):
        return self.elapsed > self.hard_s


def select_bands(src, explicit=None):
    if explicit:
        bands = list(explicit)
        if min(bands) < 1 or max(bands) > src.count or len(set(bands)) != len(bands):
            raise ValueError('Invalid explicit satellite band indices')
        return bands
    names = [x.name for x in src.colorinterp]
    if src.count == 1 and names[0] != 'palette':
        return [1]
    # Gray+alpha and RGB+alpha: alpha is a validity mask, never intensity.
    if 'gray' in names and all(n in ('gray', 'alpha') for n in names):
        return [names.index('gray') + 1]
    if all(x in names for x in ('red', 'green', 'blue')):
        return [names.index(x) + 1 for x in ('red', 'green', 'blue')]
    raise ValueError('Ambiguous satellite bands: inspect metadata and specify --sat-bands explicitly')


def validate_raster(src, crs, res):
    from rasterio.crs import CRS
    t = src.transform
    if src.crs is None or src.crs != CRS.from_user_input(crs) or not src.crs.is_projected:
        raise ValueError('Tile CRS differs from metric manifest CRS; regenerate tiles/manifest')
    if src.crs.linear_units != 'metre':
        raise ValueError('Tile CRS units must be metres')
    if not np.allclose([t.a, t.b, t.d, t.e], [res, 0, 0, -res], rtol=1e-6, atol=1e-8):
        raise ValueError('Tile resolution/orientation differs from manifest; require north-up square pixels')
    # Existing geometry thresholds are in pixels and were calibrated at 1 m/px.
    if not np.isclose(res, 1.0):
        raise ValueError('This baseline requires 1 m/px tiles; reproject first, do not silently reuse pixel thresholds')


def read_satellite(path, crs, res, bands=None):
    import rasterio
    with rasterio.open(path) as src:
        validate_raster(src, crs, res)
        selected = select_bands(src, bands)
        data = src.read(selected, out_dtype='float32')
        valid = (src.read_masks(selected) > 0).all(axis=0) & np.isfinite(data).all(axis=0)
        names = [x.name for x in src.colorinterp]
        if 'alpha' in names:
            valid &= src.read(names.index('alpha') + 1) > 0
        transform = src.transform
    lum = data.mean(axis=0)  # one band unchanged; explicit RGB average preserves old 3-band behavior
    return normalize_satellite(lum, valid) + (transform, selected)


def normalize_satellite(lum, valid):
    """Per-tile 2-98 % stretch + CLAHE (split out of read_satellite unchanged, so
    mosaic windows get exactly the kit's preprocessing). Returns (uint8, valid)."""
    if valid.mean() < .05:
        raise ValueError('Tile has less than 35% valid coverage')
    lo, hi = np.percentile(lum[valid], [2, 98])
    if hi <= lo:
        lo, hi = float(lum[valid].min()), float(lum[valid].max())
    if hi <= lo:
        raise ValueError('Constant satellite tile')
    image = np.zeros(lum.shape, np.uint8)
    image[valid] = np.clip((lum[valid]-lo)/(hi-lo)*255, 0, 255).astype(np.uint8)
    # Fill before CLAHE so nodata does not become an artificial local contrast feature.
    image[~valid] = int(np.median(image[valid]))
    image = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(image)
    image[~valid] = int(np.median(image[valid]))
    return image, valid


def sat_fft(features, valid):
    f = np.asarray(features, np.float32)
    if f.ndim != 3 or f.shape[1:] != valid.shape or not np.isfinite(f).all():
        raise ValueError('Invalid satellite features')
    f=np.where(valid[None],f,0.)
    return dict(F=fft.rfft2(f, axes=(-2,-1)), F2=fft.rfft2(f*f, axes=(-2,-1)),
                V=fft.rfft2(valid.astype(np.float32)), shape=f.shape, all_valid=bool(valid.all()))


def query_fft(features, mask, shape):
    c,h,w = features.shape
    cs,hs,ws = shape
    if c != cs or mask.shape != (h,w):
        raise ValueError('Feature/mask shape mismatch')
    if h > hs or w > ws or mask.sum() < 25:
        return None
    m = mask.astype(np.float32)
    z = (features-(features*m).sum(axis=(1,2),keepdims=True)/m.sum())*m
    norm = float(np.sqrt((z*z).sum()))
    if norm < 1e-5 or not np.isfinite(z).all():
        return None
    return dict(T=fft.rfft2(z, s=(hs,ws), axes=(-2,-1)).conj(),
                T2=fft.rfft2(z*z,s=(hs,ws),axes=(-2,-1)).conj(),
                M=fft.rfft2(m,s=(hs,ws)).conj(), norm=norm, count=float(m.sum()),
                size=(h,w), shape=shape)


def zncc_map(s, q, min_coverage=.85):
    """ZNCC on the exact intersection of thermal support and satellite validity."""
    if q is None:
        return None
    if tuple(s['shape']) != tuple(q['shape']):
        raise ValueError('Satellite/query FFT shapes differ')
    c,h,w = s['shape']; th,tw = q['size']; size=(h,w)
    numerator = fft.irfft2((s['F']*q['T']).sum(axis=0), s=size)
    sums = fft.irfft2(s['F']*q['M'], s=size, axes=(-2,-1))
    sums2 = fft.irfft2(s['F2']*q['M'], s=size, axes=(-2,-1))
    if s.get('all_valid',False):
        n=q['count']; coverage=np.ones((h,w),np.float32)
        variance=np.maximum(sums2-sums*sums/n,0).sum(axis=0)
        denom=q['norm']*np.sqrt(variance)
    else:
        n=fft.irfft2(s['V']*q['M'],s=size)
        coverage=n/q['count']; safe_n=np.maximum(n,1.)
        tsum=fft.irfft2(s['V']*q['T'],s=size,axes=(-2,-1))
        tsum2=fft.irfft2(s['V']*q['T2'],s=size,axes=(-2,-1))
        numerator-=(sums*tsum/safe_n).sum(axis=0)
        variance=np.maximum(sums2-sums*sums/safe_n,0).sum(axis=0)
        tvariance=np.maximum(tsum2-tsum*tsum/safe_n,0).sum(axis=0)
        denom=np.sqrt(variance*tvariance)
    scores = np.full((h,w),-np.inf,np.float32)
    good=(coverage >= min_coverage-1e-5) & (denom > 1e-5)
    scores[good]=np.clip(numerator[good]/denom[good],-1,1)
    return scores[:h-th+1,:w-tw+1].copy()


def fft_peaks(s, q, count=2, separation=45):
    scores=zncc_map(s,q)
    if scores is None:
        return []
    available=scores.copy(); peaks=[]
    background=scores[np.isfinite(scores)]
    mean=float(background.mean()) if len(background) else 0.
    std=float(background.std())+1e-6 if len(background) else 1.
    for _ in range(count):
        idx=np.argmax(available); r,c=np.unravel_index(idx,available.shape)
        value=float(available[r,c])
        if not np.isfinite(value):
            break
        psr=(value-mean)/std
        peaks.append((psr,value,int(r),int(c)))
        available[max(0,r-separation):r+separation+1,max(0,c-separation):c+separation+1]=-np.inf
    return peaks


def translation_clusters(a,b,radius=24.,count=2):
    if len(a)<2:
        return []
    d=np.asarray(b)-np.asarray(a); remaining=np.ones(len(d),bool); result=[]
    for _ in range(count):
        ids=np.flatnonzero(remaining)
        if len(ids)<2: break
        v=d[ids]; diff=v[:,None]-v[None,:]
        close=(diff*diff).sum(axis=-1)<=radius*radius
        i=int(np.argmax(close.sum(axis=1))); keep=close[i]
        if keep.sum()<2: break
        x,y=np.median(v[keep],axis=0)
        result.append((int(keep.sum()),float(x),float(y)))
        remaining[ids[keep]]=False
    return result


def crop_bounds(shape, origin, query_shape, window=0):
    h,w=shape; r,c=origin; th,tw=query_shape
    if window:
        wh,ww=min(window,h),min(window,w)
        rs=int(np.clip(r+th//2-wh//2,0,h-wh)); cs=int(np.clip(c+tw//2-ww//2,0,w-ww))
        return rs,cs,rs+wh,cs+ww
    pad=int(np.clip(round(.20*max(th,tw)),28,64))
    # Clamp both endpoints; negative learned origins describe legitimate partial overlap.
    return max(0,min(h,r-pad)),max(0,min(w,c-pad)),max(0,min(h,r+th+pad)),max(0,min(w,c+tw+pad))


def empty_fit(raw=0):
    return dict(ok=False,inliers=0,raw_matches=raw,inlier_frac=0.,cluster=0,rmse=None,
                scale=None,rot_deg=None,minor_std_px=0.,coverage=0.,uav_r=None,uav_c=None,
                extrapolation=None)


def fit_similarity(a,b,uav,query_shape,scale_range=(.84,1.18),max_rotation=9.):
    a=np.asarray(a,np.float64); b=np.asarray(b,np.float64); out=empty_fit(len(a))
    if len(a)<6 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return out
    clusters=translation_clusters(a,b,18.,1); out['cluster']=clusters[0][0] if clusters else 0
    M,mask=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=4.,maxIters=2000,confidence=.995)
    if M is None or mask is None or not np.isfinite(M).all(): return out
    keep=mask.ravel().astype(bool); n=int(keep.sum())
    scale=math.hypot(M[0,0],M[1,0]); rotation=abs(math.degrees(math.atan2(M[1,0],M[0,0])))
    out.update(inliers=n,inlier_frac=n/len(a),scale=scale,rot_deg=rotation)
    if n<3: return out
    ap=a[keep]; bp=b[keep]; pred=ap@M[:,:2].T+M[:,2]
    rmse=float(np.sqrt(np.mean(np.sum((pred-bp)**2,axis=1))))
    eig=np.linalg.eigvalsh(np.cov(ap.T))
    minor=float(np.sqrt(max(0.,eig[0])))
    area=cv2.contourArea(cv2.convexHull(ap.astype(np.float32)))
    radial=np.sqrt(np.mean(np.sum((ap-ap.mean(axis=0))**2,axis=1)))
    u=np.asarray(uav)@M[:,:2].T+M[:,2]
    out.update(rmse=rmse,minor_std_px=minor,coverage=float(area/(query_shape[0]*query_shape[1])),
               extrapolation=float(np.linalg.norm(np.asarray(uav)-ap.mean(axis=0))/max(radial,1.)),
               uav_c=float(u[0]),uav_r=float(u[1]),
               ok=bool(n>=7 and scale_range[0]<=scale<=scale_range[1] and rotation<=max_rotation))
    return out


def allocate(learned, fft_props, learned_budget=10, fft_budget=10, radius=35., interleave=True):
    """Separate quotas, physical-location deduplication, deterministic refill."""
    chosen=[]; groups=[[],[]]; overflow=[]
    def duplicate(p):
        return any(math.hypot(p['x']-q['x'],p['y']-q['y'])<radius for q in chosen)
    for group,(props,limit) in enumerate(((learned,learned_budget),(fft_props,fft_budget))):
        for p in props:
            if duplicate(p): continue
            if len(groups[group])<limit:
                chosen.append(p); groups[group].append(p)
            else: overflow.append(p)
    order=[]
    if interleave:
        for i in range(max(map(len,groups),default=0)):
            for g in groups:
                if i<len(g): order.append(g[i])
    else: order=groups[0]+groups[1]
    for p in overflow:
        if len(order)>=learned_budget+fft_budget: break
        if not duplicate(p): chosen.append(p); order.append(p)
    return order


def rank_hypotheses(candidates,radius=45.):
    # Invalid fits are diagnostic evidence, not valid location alternatives or support.
    clusters=[]
    for v in sorted((v for v in candidates if v['ok']),key=lambda v:v['score'],reverse=True):
        old=next((c for c in clusters if math.hypot(v['x']-c['x'],v['y']-c['y'])<=radius),None)
        if old is None:
            clusters.append(dict(v,sources={v['source']},support_tiles={v['grid_id']}))
        else:
            old['sources'].add(v['source']); old['support_tiles'].add(v['grid_id'])
    # Do not increase scores just because overlapping crops repeat the same evidence.
    return clusters


def accept(best,second=None,policy='legacy',min_inliers=9):
    if best is None or not best['ok']: return False
    ratio=best['score']/max(second['score'] if second else 0.,1.)
    if policy=='legacy':
        return bool(best['inliers']>=min_inliers and best['cluster']>=5 and (ratio>=1.25 or best['inliers']>=18))
    if policy=='review':
        high=best['alt']>=220
        return bool((best['inliers']>=32 and best['inlier_frac']>=.22 and best['minor_std_px']>=5.5) or
                    (best['inliers']>=(10 if high else 20) and best['cluster']>=(14 if high else 42) and
                     best['inlier_frac']>=(.25 if high else .34) and best['minor_std_px']>=(4.5 if high else 7.) and ratio>=1.25))
    raise ValueError('Unknown acceptance policy')
