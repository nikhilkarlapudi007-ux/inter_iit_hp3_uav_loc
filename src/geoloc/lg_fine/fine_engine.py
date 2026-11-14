"""BEV geometry and MINIMA-LightGlue adapter. Geometry starts from supplied v8."""
import math
from pathlib import Path
import cv2
import numpy as np
from fine_core import crop_bounds, fit_similarity, empty_fit, translation_clusters
from checked_lightglue_loader import load_checked

MOUNT_MATRIX=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])

def body_to_ned(yaw,pitch,roll):
    y,p,r=np.deg2rad([yaw,pitch,roll]); cy,sy=np.cos(y),np.sin(y); cp,sp=np.cos(p),np.sin(p); cr,sr=np.cos(r),np.sin(r)
    return np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]]) @ np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]]) @ np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])

def normalize_thermal_16bit(raw_img: np.ndarray, use_bilateral: bool = True) -> np.ndarray:
    img_f = raw_img.astype(np.float32)
    p1, p99 = np.percentile(img_f, (1.0, 99.0))
    if p99 - p1 < 1e-5:
        return np.zeros_like(raw_img, dtype=np.uint8)
    stretched = np.clip((img_f - p1) / (p99 - p1), 0.0, 1.0)
    img_u8 = (stretched * 255.0).astype(np.uint8)
    if use_bilateral:
        img_u8 = cv2.bilateralFilter(img_u8, d=5, sigmaColor=25, sigmaSpace=25)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    return clahe.apply(img_u8)

def extract_structural_channels(img_u8: np.ndarray, valid_mask: np.ndarray = None) -> np.ndarray:
    img_f = img_u8.astype(np.float32) / 255.0
    if valid_mask is not None:
        kernel = np.ones((7, 7), np.uint8)
        eroded = cv2.erode(valid_mask.astype(np.uint8), kernel, iterations=2) > 0
    else:
        eroded = np.ones_like(img_u8, dtype=bool)

    gx = cv2.Scharr(img_f, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(img_f, cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy)
    grad[~eroded] = 0.0

    local_mean = cv2.GaussianBlur(grad, (31, 31), 7.0)
    local_sq = cv2.GaussianBlur(grad * grad, (31, 31), 7.0)
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 1e-4))
    ch0 = np.clip((grad - local_mean) / (local_std + 0.05), -2.5, 2.5)
    ch0[~eroded] = 0.0

    blur1 = cv2.GaussianBlur(img_f, (5, 5), 1.0)
    blur2 = cv2.GaussianBlur(img_f, (17, 17), 3.5)
    dog = np.abs(blur1 - blur2)
    dog_mean = cv2.GaussianBlur(dog, (31, 31), 7.0)
    dog_std = np.sqrt(np.maximum(cv2.GaussianBlur(dog * dog, (31, 31), 7.0) - dog_mean * dog_mean, 1e-4))
    ch1 = np.clip((dog - dog_mean) / (dog_std + 0.03), -2.5, 2.5)
    ch1[~eroded] = 0.0

    return np.stack([ch0, ch1], axis=0)

def _project_grid_to_thermal(img_u8, row, R_ned_to_cam, north_max, east_min, bev_h, bev_w, res_m, alt_m):
    h_img, w_img = img_u8.shape[:2]
    norths = north_max - np.arange(bev_h, dtype=np.float64) * res_m
    easts = east_min + np.arange(bev_w, dtype=np.float64) * res_m
    E_grid, N_grid = np.meshgrid(easts, norths)
    D_grid = np.full_like(N_grid, float(alt_m))

    pts_ned = np.stack([N_grid, E_grid, D_grid], axis=-1)
    pts_cam = pts_ned @ R_ned_to_cam.T

    valid_z = pts_cam[:, :, 2] > 1e-4
    x = np.zeros_like(N_grid)
    y = np.zeros_like(N_grid)
    x[valid_z] = pts_cam[:, :, 0][valid_z] / pts_cam[:, :, 2][valid_z]
    y[valid_z] = pts_cam[:, :, 1][valid_z] / pts_cam[:, :, 2][valid_z]

    r2 = x * x + y * y
    radial = 1.0 + row.cam_k1 * r2 + row.cam_k2 * (r2 ** 2) + row.cam_k3 * (r2 ** 3)
    x_dist = x * radial + 2.0 * row.cam_p1 * x * y + row.cam_p2 * (r2 + 2.0 * x * x)
    y_dist = y * radial + row.cam_p1 * (r2 + 2.0 * y * y) + 2.0 * row.cam_p2 * x * y

    map_u = (x_dist * row.cam_fx + row.cam_cx).astype(np.float32)
    map_v = (y_dist * row.cam_fy + row.cam_cy).astype(np.float32)

    in_bounds = (
        valid_z
        & (map_u >= 0) & (map_u <= w_img - 1)
        & (map_v >= 0) & (map_v <= h_img - 1)
    )
    bev = cv2.remap(img_u8, map_u, map_v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    med_val = int(np.median(bev[in_bounds])) if in_bounds.any() else 128
    bev[~in_bounds] = med_val
    return bev, in_bounds

def rectify_thermal_to_bev_locked(raw_img: np.ndarray, row, target_res_m: float = 1.0,
                                  upscale: float = 1.0, alt_scale: float = 1.0,
                                  grid_conv_deg: float = 0.0):
    img_u8 = normalize_thermal_16bit(raw_img)
    eff_alt = float(row.alt) * alt_scale
    eff_yaw = float(row.yaw) - grid_conv_deg

    R_cam_to_ned = body_to_ned(eff_yaw, row.pitch, row.roll) @ MOUNT_MATRIX
    R_ned_to_cam = R_cam_to_ned.T

    opt_axis_ned = R_cam_to_ned @ np.array([0.0, 0.0, 1.0])
    if opt_axis_ned[2] <= 0.05:
        raise ValueError("Camera optical axis points near/above horizon")

    center_north = eff_alt * (opt_axis_ned[0] / opt_axis_ned[2])
    center_east = eff_alt * (opt_axis_ned[1] / opt_axis_ned[2])

    half_span = min(max(eff_alt * 1.40, 80.0), eff_alt * 2.5)
    north_max = center_north + half_span
    north_min = center_north - half_span
    east_min = center_east - half_span
    east_max = center_east + half_span

    bev_h = max(16, int(round((north_max - north_min) / target_res_m)))
    bev_w = max(16, int(round((east_max - east_min) / target_res_m)))

    if bev_h * bev_w > 4_000_000:
        raise ValueError("BEV exceeds 4M pixels: requires a tested reference pyramid, not an unbounded allocation")

    bev_full, in_bounds = _project_grid_to_thermal(
        img_u8, row, R_ned_to_cam, north_max, east_min, bev_h, bev_w, target_res_m, eff_alt
    )
    ys, xs = np.where(in_bounds)
    if len(ys) < 25:
        raise ValueError("Rectified footprint has too few valid pixels")

    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1

    bev_1m = bev_full[r0:r1, c0:c1].copy()
    mask_1m = in_bounds[r0:r1, c0:c1].copy()

    crop_north_max = north_max - r0 * target_res_m
    crop_east_min = east_min + c0 * target_res_m

    if upscale > 1.01:
        up_h = int(round(bev_1m.shape[0] * upscale))
        up_w = int(round(bev_1m.shape[1] * upscale))
        up_res_m = target_res_m / upscale
        bev_up, mask_up = _project_grid_to_thermal(
            img_u8, row, R_ned_to_cam, crop_north_max, crop_east_min, up_h, up_w, up_res_m, eff_alt
        )
    else:
        bev_up, mask_up = bev_1m, mask_1m

    return bev_1m, mask_1m, bev_up, mask_up, (crop_north_max, crop_east_min, target_res_m)

def compute_ideaforge_score(error_m: float, alt_m: float, fx_px: float, matched: bool):
    if not matched:
        return 0, 0.0
    gsd = max(alt_m, 100.0) / fx_px
    sigma = math.sqrt(8.0 ** 2 + (3.0 * gsd) ** 2)
    if error_m <= 1.0 * sigma:
        return 10, sigma
    elif error_m <= 2.0 * sigma:
        return 6, sigma
    elif error_m <= 4.0 * sigma:
        return 3, sigma
    elif error_m <= 8.0 * sigma:
        return 0, sigma
    else:
        return -20, sigma


class Engine:
    def __init__(self,weights,device='cpu',resize=1024,tile_keypoints=2048,crop_keypoints=1024,pixel_align=True):
        import torch
        from lightglue import LightGlue, SuperPoint
        self.torch=torch; self.device=torch.device(device); self.resize=resize
        self.pixel_align=pixel_align; self.crop_cache={}; self.crop_cache_hits=0
        self.sp_tile=SuperPoint(max_num_keypoints=tile_keypoints,nms_radius=3,detection_threshold=.0005).eval().to(self.device)
        self.sp_crop=SuperPoint(max_num_keypoints=crop_keypoints,nms_radius=3,detection_threshold=.0005).eval().to(self.device)
        self.matcher=LightGlue(features='superpoint').eval().to(self.device)
        ckpt=torch.load(weights,map_location='cpu',weights_only=True)
        state=ckpt.get('state_dict',ckpt.get('model',ckpt)); cleaned={}
        for key,value in state.items():
            new=key
            # Handle nested wrappers in any order without hiding name collisions.
            prefixes=('module.','model.matcher.','matcher.','model.','lightglue.')
            while True:
                prefix=next((p for p in prefixes if new.startswith(p)),None)
                if prefix is None: break
                new=new[len(prefix):]
            if new.startswith('superpoint.'): continue
            if new in cleaned: raise ValueError(f'Checkpoint prefix collision: {new}')
            cleaned[new]=value
        load_checked(self.matcher,cleaned)

    def sync(self):
        if self.device.type=='cuda': self.torch.cuda.synchronize(self.device)
        elif self.device.type=='mps': self.torch.mps.synchronize()

    def reset_query(self):
        self.crop_cache.clear(); self.crop_cache_hits=0

    def extract(self,image,mask,full=False):
        torch=self.torch
        with torch.inference_mode():
            tensor=torch.from_numpy(np.ascontiguousarray(image)).float()[None,None].to(self.device)/255.
            feats=(self.sp_tile if full else self.sp_crop).extract(tensor,resize=self.resize or None)
            safe=cv2.erode(mask.astype(np.uint8),np.ones((7,7),np.uint8),iterations=2)>0
            k=feats['keypoints'][0].cpu().numpy()
            xs=np.rint(k[:,0]).astype(int); ys=np.rint(k[:,1]).astype(int)
            inside=(xs>=0)&(ys>=0)&(xs<safe.shape[1])&(ys<safe.shape[0])
            keep=np.zeros(len(k),bool); keep[inside]=safe[ys[inside],xs[inside]]
            take=torch.from_numpy(keep).to(self.device)
            return dict(keypoints=feats['keypoints'][:,take,:],keypoint_scores=feats['keypoint_scores'][:,take],
                        descriptors=feats['descriptors'][:,take,:],image_size=feats['image_size'])

    def matches(self,a,b):
        if a['keypoints'].shape[1]<8 or b['keypoints'].shape[1]<8:
            return np.empty((0,2)),np.empty((0,2))
        with self.torch.inference_mode():
            m=self.matcher({'image0':a,'image1':b})['matches'][0].cpu().numpy()
            return a['keypoints'][0].cpu().numpy()[m[:,0]],b['keypoints'][0].cpu().numpy()[m[:,1]]

    def proposals(self,query,tile,query_shape,clip_origins=False):
        a,b=self.matches(query,tile['feats_full']); h,w=tile['sat_u8'].shape; th,tw=query_shape
        result=[]
        for count,x,y in translation_clusters(a,b,24.,2):
            r,c=int(round(y)),int(round(x))
            if clip_origins:
                r=int(np.clip(r,0,max(0,h-th))); c=int(np.clip(c,0,max(0,w-tw)))
            result.append((count,r,c))
        return result

    def verify(self,query_up,uav,tile,origin,query_shape,upscale=1.,window=0):
        bounds=crop_bounds(tile['sat_u8'].shape,origin,query_shape,window)
        rs,cs,re,ce=bounds
        if re-rs<32 or ce-cs<32: return empty_fit()
        image=tile['sat_u8'][rs:re,cs:ce]; mask=tile['valid'][rs:re,cs:ce]
        if mask.mean()<.60: return empty_fit()
        key=(tile['cache_key'],bounds,float(upscale))
        if key in self.crop_cache:
            sat=self.crop_cache[key]; self.crop_cache_hits+=1
        else:
            if upscale>1.01:
                size=(round(image.shape[1]*upscale),round(image.shape[0]*upscale))
                image=cv2.resize(image,size,interpolation=cv2.INTER_CUBIC)
                mask=cv2.resize(mask.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)>0
            sat=self.extract(image,mask)
            self.crop_cache[key]=sat
        a,b=self.matches(query_up,sat)
        a=a/upscale
        if upscale>1.01 and self.pixel_align:
            b=(b+.5)/upscale-.5
        else: b=b/upscale
        b=b+np.array([cs,rs])
        return fit_similarity(a,b,uav,query_shape)
