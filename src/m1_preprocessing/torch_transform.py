"""M1 como transformación de dataset, para entrenar y evaluar detectores con él.

:mod:`src.m1_preprocessing.pipeline` trabaja con arreglos BGR de 8 bits; los
datasets de detección entregan tensores RGB float. :class:`PreprocessTransform`
une ambos para aplicar la misma variante de M1

* al evaluar (:mod:`src.m1_preprocessing.ap_experiment`), y
* al entrenar (``--preprocess`` del entrenador), en entrenamiento y validación.

Las variantes ``m1_v2`` (:data:`~src.m1_preprocessing.pipeline.TRAINING_CONFIG`)
incluyen el redimensionado Full HD, un paso geométrico: cajas, máscaras y áreas
del target se mueven con la misma matriz afín. Usan el encuadre "full", así no se
corta nada. Al entrenar no hay máscara ni quitado de fondo: muchas fotos del
dataset son acercamientos sin un auto completo.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional


import cv2
import numpy as np
import torch

from src.m1_preprocessing import full_hd as fhd
from src.m1_preprocessing.pipeline import TRAINING_CONFIG, PreprocessConfig, run_m1

BASELINE = "raw"

#: Nombre de variante -> configuración de M1 (``None`` = imágenes sin tocar).
VARIANTS: Dict[str, Optional[PreprocessConfig]] = {
    BASELINE: None,
    "clahe": PreprocessConfig(clahe=True),
    "m1_v2": TRAINING_CONFIG,
}


class PreprocessTransform:
    """Transformación de dataset que aplica una variante de M1 al tensor de imagen.

    El dataset entrega tensores RGB float en [0, 1]; M1 trabaja con BGR de 8 bits.
    La ida y vuelta por uint8 es exacta para imágenes de archivos de 8 bits. Los
    pasos fotométricos no tocan el target; con ``full_hd`` también se transforman
    sus cajas, máscaras y áreas. El tiempo por imagen se guarda en ``seconds``.

    Argumentos:
        config: Los pasos de M1 a correr.
        name: Nombre de la variante; solo lo usa ``repr`` (termina en los logs).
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
        steps = [step for step, on in (("clahe", self.config.clahe),) if on]
        label = self.name or "+".join(steps) or "none"
        return f"M1Preprocess({label})"


def transform_target(target: dict, params: dict) -> dict:
    """Mueve cajas, máscaras y áreas de un target de detección con la afín Full HD de ``params``."""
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
    """La transformación de un nombre de variante, o ``None`` para ``raw``."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown M1 variant {variant!r}; known: {sorted(VARIANTS)}")
    config = VARIANTS[variant]
    return PreprocessTransform(config, variant) if config is not None else None
