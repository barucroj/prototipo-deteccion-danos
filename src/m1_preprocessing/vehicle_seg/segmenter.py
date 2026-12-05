"""Máscara del vehículo: U2-Net afinada, acotada por la caja de Mask R-CNN, con Mask R-CNN de respaldo."""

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
    """``mask`` es uint8 {0, 255}; ``u2net_recall`` es la fracción del auto de Mask R-CNN que cubre U2-Net."""

    mask: np.ndarray
    detections: list = field(default_factory=list)
    gated: bool = False
    fused: bool = False
    u2net_recall: Optional[float] = None

    @property
    def coverage(self) -> float:
        return float((self.mask > 0).mean())


class VehicleSegmenter:
    """Carga U2-Net y el detector de vehículos una vez; :func:`get_segmenter` guarda uno por dispositivo."""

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
        """Máscara del vehículo principal (el más grande); pasa ``detections`` para reutilizar una detección previa."""
        sal = predict_saliency(self.net, rgb, self.device, self.input_size)
        dets = self.detect(rgb) if detections is None else detections
        if not dets:
            return SegmentationResult(refine_mask(sal, self.threshold), dets)
        main = dets[0]
        gate = box_gate(sal.shape, [main["box"]])
        mask = refine_mask(sal, self.threshold, gate=gate)
        if main.get("mask") is None:
            return SegmentationResult(mask, dets, gated=True)
        # Respaldo: si U2-Net cubre poco del auto que ve Mask R-CNN (auto oscuro,
        # contraluz, reflejos) se fusionan ambas probabilidades.
        mr = main["mask"] >= 0.5
        recall = float(((mask > 0) & mr).sum() / max(mr.sum(), 1))
        fused = recall < self.fuse_recall
        if fused:
            mask = refine_mask(np.maximum(sal, main["mask"]), self.threshold, gate=gate)
        return SegmentationResult(mask, dets, gated=True, fused=fused, u2net_recall=recall)


_CACHE: dict = {}
_LOCK = threading.Lock()


def get_segmenter(device=None) -> VehicleSegmenter:
    """:class:`VehicleSegmenter` del proceso (los modelos ocupan ~360 MB; se cargan en el primer uso)."""
    key = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = VehicleSegmenter(key)
        return _CACHE[key]
