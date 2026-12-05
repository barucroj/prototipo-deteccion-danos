"""Detector de vehículos (Mask R-CNN ResNet50-FPN v2, pesos COCO, sin reentrenar).

U2-Net es un modelo de *saliencia*: no sabe qué es un auto. El detector dice si
hay vehículo (si no, M1 rechaza la foto), su caja enfoca a U2-Net en el auto y
su máscara de instancia es el respaldo cuando U2-Net pierde parte de la
carrocería (autos oscuros, contraluz).

Los pesos COCO se leen de ``models/checkpoints/vehicle_seg`` para no depender de
la caché de descargas de torchvision.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

from src.m1_preprocessing.vehicle_seg.model import WEIGHTS_DIR

DEFAULT_DETECTOR_WEIGHTS = WEIGHTS_DIR / "maskrcnn_resnet50_fpn_v2_coco.pth"

#: Ids COCO de torchvision de las clases que cuentan como "vehículo".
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
    """Vehículos de una imagen RGB. La imagen se reduce a ``max_side`` por velocidad."""

    def __init__(self, device, score_thr: float = 0.5, max_side: int = 1024, weights_path=None):
        self.model = _build_model(weights_path).to(device).eval()
        self.device = device
        self.score_thr = score_thr
        self.max_side = max_side

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray, with_masks: bool = True) -> list:
        """Detecciones ordenadas por área de caja, de mayor a menor.

        Cada una es ``{"box": (x1, y1, x2, y2), "score", "label", "mask"}`` en
        píxeles de ``rgb``; ``mask`` es float32 (H, W) en [0, 1] (``None`` sin
        ``with_masks``).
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
