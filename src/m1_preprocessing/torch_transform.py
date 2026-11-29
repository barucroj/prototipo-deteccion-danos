"""M1 as a dataset transform, for training and evaluating detectors with it.

:mod:`src.m1_preprocessing.pipeline` works on 8-bit BGR arrays; the detection
datasets yield RGB float tensors. :class:`PreprocessTransform` bridges the
two so the same M1 variant can be applied

* at evaluation time (:mod:`src.m1_preprocessing.ap_experiment`), and
* at training time (``--preprocess`` of the shared trainer), to both the
  training and the validation split.

The ``m1_v2`` variants (:data:`~src.m1_preprocessing.pipeline.TRAINING_CONFIG`)
include the Full HD resize, a geometric step: boxes, masks and areas of the
target are moved with the same affine matrix. They use the "full" framing, so
nothing is cut and every annotation survives. No vehicle mask nor background
removal at training time: many dataset photos are close-ups where no whole car
is visible.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from dataclasses import replace

import cv2
import numpy as np
import torch

from src.m1_preprocessing import full_hd as fhd
from src.m1_preprocessing.pipeline import TRAINING_CONFIG, PreprocessConfig, run_m1

BASELINE = "raw"

#: Variant name -> M1 configuration (``None`` = images untouched).
VARIANTS: Dict[str, Optional[PreprocessConfig]] = {
    BASELINE: None,
    "specular": PreprocessConfig(specular=True, clahe=False),
    "clahe": PreprocessConfig(specular=False, clahe=True),
    "both": PreprocessConfig(specular=True, clahe=True),
    "m1_v2": TRAINING_CONFIG,
    "m1_v2_specular": replace(TRAINING_CONFIG, specular=True),
}


class PreprocessTransform:
    """Dataset transform that applies an M1 variant to the image tensor.

    The dataset yields RGB float tensors in [0, 1]; M1 works on 8-bit BGR.
    The round trip through uint8 is exact for images loaded from 8-bit files.
    Photometric steps leave the target untouched; with ``full_hd`` its boxes,
    masks and areas are transformed too. Per-image processing time is kept in
    ``seconds``.

    Args:
        config: The M1 steps to run.
        name: Variant name, only used by ``repr`` (it ends up in the logs).
    """

    def __init__(self, config: PreprocessConfig, name: Optional[str] = None):
        self.config = config
        self.name = name
        self.seconds: List[float] = []

    def __call__(self, image: torch.Tensor, target: dict):
        rgb = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        start = time.perf_counter()
        result = run_m1(bgr, self.config)
        self.seconds.append(time.perf_counter() - start)
        out = np.ascontiguousarray(result.image[:, :, ::-1]).astype(np.float32) / 255.0
        if result.full_hd is not None:
            target = transform_target(target, result.full_hd)
        return torch.from_numpy(out).permute(2, 0, 1), target

    def __repr__(self):
        steps = [step for step, on in (("specular", self.config.specular),
                                       ("clahe", self.config.clahe)) if on]
        label = self.name or "+".join(steps) or "none"
        return f"M1Preprocess({label})"


def transform_target(target: dict, params: dict) -> dict:
    """Move the boxes, masks and areas of a detection target with the Full HD affine of ``params``."""
    target = dict(target)
    scale = float(params["escala"])
    if "boxes" in target and target["boxes"].numel():
        boxes = fhd.transform_boxes(target["boxes"].numpy(), params)
        target["boxes"] = torch.as_tensor(boxes, dtype=target["boxes"].dtype)
    if "area" in target:
        target["area"] = target["area"] * (scale * scale)
    if "masks" in target:
        tw, th = params["tam_salida"]
        masks = target["masks"].numpy()
        matrix = np.array(params["afin_original_a_salida"], np.float64)
        warped = [cv2.warpAffine(m.astype(np.uint8), matrix, (tw, th), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) for m in masks]
        stacked = np.stack(warped) if warped else np.zeros((0, th, tw), np.uint8)
        target["masks"] = torch.as_tensor(stacked, dtype=target["masks"].dtype)
    return target


def build_preprocess_transform(variant: str) -> Optional[PreprocessTransform]:
    """The transform for a variant name, or ``None`` for ``raw``."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown M1 variant {variant!r}; known: {sorted(VARIANTS)}")
    config = VARIANTS[variant]
    return PreprocessTransform(config, variant) if config is not None else None
