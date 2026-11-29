"""Post-procesamiento de la saliencia de U2-Net orientado a vehiculos."""

from __future__ import annotations

import cv2
import numpy as np


def box_gate(shape: tuple[int, int], boxes: list[tuple[float, float, float, float]], pad: float = 0.03) -> np.ndarray:
    """Mascara binaria con la union de las cajas (ligeramente ampliadas)."""
    h, w = shape
    gate = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        px, py = pad * (x2 - x1), pad * (y2 - y1)
        xa, ya = int(max(0, x1 - px)), int(max(0, y1 - py))
        xb, yb = int(min(w, x2 + px)), int(min(h, y2 + py))
        gate[ya:yb, xa:xb] = 1
    return gate


def refine_mask(
    saliency: np.ndarray,
    threshold: float = 0.5,
    gate: np.ndarray | None = None,
    min_area_ratio: float = 0.01,
    keep_largest: bool = True,
) -> np.ndarray:
    """Saliencia [0,1] -> mascara binaria uint8 {0,255} limpia.

    1. Umbral.
    2. (Opcional) recorte con la caja del detector de vehiculos.
    3. Apertura/cierre morfologico (ruido y huecos pequenos).
    4. Conserva la componente conectada mas grande (el vehiculo) o las que superen min_area_ratio.
    5. Rellena huecos internos (ventanas/reflejos que U2-Net a veces deja fuera).
    """
    h, w = saliency.shape
    mask = (saliency >= threshold).astype(np.uint8)
    if gate is not None:
        mask &= gate

    k = max(3, int(round(min(h, w) * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        if keep_largest:
            keep = [1 + int(np.argmax(areas))]
        else:
            keep = [1 + i for i, a in enumerate(areas) if a >= min_area_ratio * h * w]
        mask = np.isin(labels, keep).astype(np.uint8)

    # Rellenar huecos internos: contornos externos rellenos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled * 255
