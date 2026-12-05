"""Carga e inferencia de U2-Net (detección de objeto saliente, Qin et al. 2020).

La arquitectura es la oficial (:mod:`.u2net_arch`). M1 usa los pesos
``u2net_vehicle.pth``: U2-Net afinada con fotos propias de vehículos
(batch1/batch2, sin fondo, pegadas sobre escenas reales de calle;
``scripts/vehicle_seg/train_u2net.py``). ``u2net.pth`` es el checkpoint oficial
desde el que parte el afinado.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.m1_preprocessing.vehicle_seg.u2net_arch import U2NET, U2NETP

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEIGHTS_DIR = PROJECT_ROOT / "models" / "checkpoints" / "vehicle_seg"
DEFAULT_U2NET_WEIGHTS = WEIGHTS_DIR / "u2net_vehicle.pth"

# Normalización ImageNet, como ToTensorLab(flag=0) del repositorio oficial.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_u2net(variant: str = "u2net", device="cuda", weights: str | os.PathLike | None = None) -> torch.nn.Module:
    """U2NET (176 MB) o U2NETP (4.7 MB) con ``weights`` (por defecto ``<variant>.pth`` en :data:`WEIGHTS_DIR`)."""
    net = U2NET(3, 1) if variant == "u2net" else U2NETP(3, 1)
    weights = Path(weights) if weights else WEIGHTS_DIR / f"{variant}.pth"
    if not weights.exists():
        raise FileNotFoundError(f"Faltan los pesos de U2-Net: {weights}")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.to(device).eval()


def preprocess(rgb: np.ndarray, size: int = 320) -> torch.Tensor:
    """RGB uint8 (H, W, 3) -> tensor normalizado (1, 3, size, size), como el repositorio oficial."""
    t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t = t / max(float(t.max()), 1e-6)
    mean = torch.from_numpy(_MEAN).view(1, 3, 1, 1)
    std = torch.from_numpy(_STD).view(1, 3, 1, 1)
    return (t - mean) / std


@torch.inference_mode()
def predict_saliency(net: torch.nn.Module, rgb: np.ndarray, device, size: int = 320) -> np.ndarray:
    """Mapa de saliencia float32 en [0, 1] a la resolución de ``rgb``."""
    h, w = rgb.shape[:2]
    d1 = net(preprocess(rgb, size).to(device))[0]  # salida fusionada (d0 en el artículo)
    d1 = F.interpolate(d1, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
    mn, mx = d1.min(), d1.max()
    return ((d1 - mn) / (mx - mn + 1e-8)).float().cpu().numpy()  # normPRED del repositorio oficial
