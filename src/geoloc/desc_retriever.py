"""
Generic global-descriptor retriever on any timm backbone (ConvNeXt, DINOv2, ...), with the same
interface as :class:`src.geoloc.swin_retriever.SwinRetriever` (``extract_descriptor``,
``extract_batch_descriptors``), so that :func:`src.geoloc.swin_coarse.build_swin_index` and
:class:`src.geoloc.swin_coarse.SwinCoarse` can build and query a window index for it (``tag``).

The preprocessing is the one the Swin retriever uses (grey -> CLAHE -> 3 channels -> resize ->
ImageNet normalisation), so descriptors of different backbones are comparable in how they see
the data.  Weights are loaded from a local file (no download at run time).
"""

from __future__ import annotations

import os
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import timm  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class DescriptorRetriever:
    def __init__(self, model_name: str, weights_path: Optional[str] = None, input_size: int = 224,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu", batch_size: int = 32) -> None:
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.input_size = int(input_size)
        kw = dict(pretrained=False, num_classes=0)
        if "vit" in model_name or "dinov2" in model_name:
            kw["img_size"] = self.input_size          # DINOv2 defaults to 518 px; positional embeddings are resampled
        self.model = timm.create_model(model_name, **kw)
        if weights_path:
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
            sd = sd.get("model", sd.get("state_dict", sd))
            if "vit" in model_name or "dinov2" in model_name:
                from timm.layers import resample_abs_pos_embed
                if "pos_embed" in sd and sd["pos_embed"].shape != self.model.pos_embed.shape:
                    sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], self.model.patch_embed.grid_size,
                                                             num_prefix_tokens=1)
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            missing = [m for m in missing if not m.startswith("head")]
            if missing:
                raise RuntimeError(f"{model_name}: checkpoint is missing {len(missing)} tensors: {missing[:5]}")
        self.model = self.model.to(self.device).eval()
        self.embed_dim = int(self.model.num_features)
        self.name = model_name

    def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        gray = img if img.ndim == 2 else (img[:, :, 3] if img.shape[2] >= 4 else
                                          (img[:, :, 0] if img.shape[2] == 1 else cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)))
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        rgb = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        return x.transpose(2, 0, 1)

    @torch.inference_mode()
    def extract_batch_descriptors(self, imgs: List[np.ndarray]) -> np.ndarray:
        if not imgs:
            return np.empty((0, self.embed_dim), np.float32)
        out = []
        for i in range(0, len(imgs), self.batch_size):
            x = torch.from_numpy(np.stack([self.preprocess_image(im) for im in imgs[i:i + self.batch_size]])).to(self.device)
            out.append(F.normalize(self.model(x), p=2, dim=-1).float().cpu().numpy())
        return np.vstack(out)

    def extract_descriptor(self, img: np.ndarray) -> np.ndarray:
        return self.extract_batch_descriptors([img])[0]
