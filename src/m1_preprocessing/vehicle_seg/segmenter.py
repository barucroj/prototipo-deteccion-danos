"""Vehicle mask: fine-tuned U2-Net, gated by the Mask R-CNN box, with Mask R-CNN as fallback."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from src.m1_preprocessing.vehicle_seg.model import DEFAULT_U2NET_WEIGHTS, load_u2net, predict_saliency
from src.m1_preprocessing.vehicle_seg.postprocess import box_gate, refine_mask


@dataclass
class SegmentationResult:
    """``mask`` is uint8 {0, 255}; ``u2net_recall`` is the share of the Mask R-CNN car that U2-Net covers."""

    mask: np.ndarray
    detections: list = field(default_factory=list)
    gated: bool = False
    fused: bool = False
    u2net_recall: Optional[float] = None

    @property
    def coverage(self) -> float:
        return float((self.mask > 0).mean())


class VehicleSegmenter:
    """Loads U2-Net and the vehicle detector once; :func:`get_segmenter` keeps one per device."""

    def __init__(self, device=None, weights=None, threshold: float = 0.5, det_score: float = 0.5,
                 fuse_recall: float = 0.8, input_size: int = 320):
        from src.m1_preprocessing.vehicle_seg.detector import VehicleDetector

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = load_u2net("u2net", self.device, weights or DEFAULT_U2NET_WEIGHTS)
        self.detector = VehicleDetector(self.device, score_thr=det_score)
        self.threshold = threshold
        self.fuse_recall = fuse_recall
        self.input_size = input_size

    def detect(self, rgb: np.ndarray) -> list:
        return self.detector.detect(rgb)

    def segment(self, rgb: np.ndarray, detections: Optional[list] = None) -> SegmentationResult:
        """Mask of the main (largest) vehicle; pass ``detections`` to reuse a previous detection."""
        sal = predict_saliency(self.net, rgb, self.device, self.input_size)
        dets = self.detect(rgb) if detections is None else detections
        if not dets:
            return SegmentationResult(refine_mask(sal, self.threshold), dets)
        main = dets[0]
        gate = box_gate(sal.shape, [main["box"]])
        mask = refine_mask(sal, self.threshold, gate=gate)
        if main.get("mask") is None:
            return SegmentationResult(mask, dets, gated=True)
        # Fallback: when U2-Net covers little of the car seen by Mask R-CNN (dark car,
        # backlight, reflections) both probabilities are fused.
        mr = main["mask"] >= 0.5
        recall = float(((mask > 0) & mr).sum() / max(mr.sum(), 1))
        fused = recall < self.fuse_recall
        if fused:
            mask = refine_mask(np.maximum(sal, main["mask"]), self.threshold, gate=gate)
        return SegmentationResult(mask, dets, gated=True, fused=fused, u2net_recall=recall)


_CACHE: dict = {}
_LOCK = threading.Lock()


def get_segmenter(device=None) -> VehicleSegmenter:
    """Process-wide :class:`VehicleSegmenter` (the models take ~360 MB; loaded on first use)."""
    key = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = VehicleSegmenter(key)
        return _CACHE[key]
