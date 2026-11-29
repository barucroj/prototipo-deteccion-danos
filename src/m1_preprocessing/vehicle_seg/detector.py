"""Vehicle detector (Mask R-CNN ResNet50-FPN v2, COCO weights, not retrained).

U2-Net is a *saliency* model: it does not know what a car is. The detector
tells whether there is a vehicle at all (M1 rejects the photo otherwise), its
box focuses U2-Net on the car, and its instance mask is the fallback when
U2-Net misses part of the body (dark cars, backlight).

The COCO weights are read from ``models/checkpoints/vehicle_seg`` so the
project does not depend on the torchvision download cache.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

from src.m1_preprocessing.vehicle_seg.model import WEIGHTS_DIR

DEFAULT_DETECTOR_WEIGHTS = WEIGHTS_DIR / "maskrcnn_resnet50_fpn_v2_coco.pth"

#: torchvision COCO ids of the classes kept as "vehicle".
VEHICLE_CLASSES = {3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


def _build_model(weights_path=None):
    path = weights_path or DEFAULT_DETECTOR_WEIGHTS
    if path is not None and path.exists():
        model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_score_thresh=0.2)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights
    return maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=0.2)


class VehicleDetector:
    """Vehicles of an RGB image. The image is reduced to ``max_side`` for speed."""

    def __init__(self, device, score_thr: float = 0.5, max_side: int = 1024, weights_path=None):
        self.model = _build_model(weights_path).to(device).eval()
        self.device = device
        self.score_thr = score_thr
        self.max_side = max_side

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray, with_masks: bool = True) -> list:
        """Detections sorted by box area, largest first.

        Each one is ``{"box": (x1, y1, x2, y2), "score", "label", "mask"}`` in
        pixels of ``rgb``; ``mask`` is float32 (H, W) in [0, 1] (``None``
        without ``with_masks``).
        """
        h, w = rgb.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255).unsqueeze(0)
        if scale < 1.0:
            t = F.interpolate(t, scale_factor=scale, mode="bilinear", align_corners=False)
        out = self.model(t.to(self.device))[0]
        dets = []
        for i, (box, score, label) in enumerate(zip(out["boxes"], out["scores"], out["labels"])):
            lab = int(label)
            if lab not in VEHICLE_CLASSES or float(score) < self.score_thr:
                continue
            mask = None
            if with_masks:
                mask = F.interpolate(out["masks"][i:i + 1], size=(h, w), mode="bilinear",
                                     align_corners=False)[0, 0].float().cpu().numpy()
            x1, y1, x2, y2 = (box / scale).tolist()
            dets.append({"box": (x1, y1, x2, y2), "score": float(score), "label": VEHICLE_CLASSES[lab],
                         "mask": mask})
        dets.sort(key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), reverse=True)
        return dets
