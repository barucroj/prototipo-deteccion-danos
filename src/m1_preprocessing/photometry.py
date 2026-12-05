"""Correcciones fotométricas de M1: balance de blancos, gamma, ruido, especificación de histograma, CLAHE.

Todas reciben y devuelven imágenes BGR de 8 bits del mismo tamaño, así cajas y
máscaras no cambian. Los pasos de histograma trabajan solo sobre la luminancia
(L de LAB), así se conserva el tono y, con máscara, solo sobre el vehículo.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

#: Las máscaras con menos píxeles que esto se tratan como "sin vehículo".
MIN_MASK_PIXELS = 100


def luminance(image_bgr: np.ndarray) -> float:
    """Media de L de LAB en [0, 1]."""
    return float(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].mean() / 255.0)


def sharpness(image_bgr: np.ndarray) -> float:
    """Varianza del Laplaciano (mayor = más nítida). Compara solo a la misma escala."""
    return float(cv2.Laplacian(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def white_balance(image_bgr: np.ndarray, strength: float = 0.7) -> Tuple[np.ndarray, List[float]]:
    """Balance de blancos de mundo gris estimado sobre toda la escena.

    El fondo ayuda a estimar el color de la luz, así las ganancias se calculan
    antes de enmascarar. Se ignoran los píxeles muy oscuros y saturados
    (percentiles 5 y 95 de luminancia), las ganancias se recortan a [0.7, 1.4] y
    se mezclan con ``strength`` (0 = apagado, 1 = mundo gris completo).

    Devuelve:
        ``(image, gains)`` con las ganancias B, G, R aplicadas.
    """
    f = image_bgr.astype(np.float32)
    lum = f.mean(2)
    lo, hi = np.percentile(lum, [5, 95])
    sel = (lum > lo) & (lum < hi)
    means = f[sel].mean(0) if sel.any() else f.reshape(-1, 3).mean(0)
    gains = np.clip(means.mean() / np.maximum(means, 1e-3), 0.7, 1.4)
    gains = 1 + strength * (gains - 1)
    return np.clip(f * gains, 0, 255).astype(np.uint8), [round(float(g), 3) for g in gains]


def auto_gamma(image_bgr: np.ndarray, target: float = 0.45) -> Tuple[np.ndarray, float]:
    """Aclara una imagen oscura hasta que su luminancia mediana llegue a ``target``; nunca oscurece.

    Devuelve:
        ``(image, gamma)``; ``gamma == 1.0`` significa sin cambio.
    """
    L = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    median = max(float(np.median(L)) / 255.0, 1e-3)
    if median >= target:
        return image_bgr, 1.0
    gamma = float(np.clip(np.log(target) / np.log(median), 0.4, 1.0))
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return lut[image_bgr], round(gamma, 3)


def noise_sigma(image_bgr: np.ndarray) -> float:
    """Estimación rápida de la sigma del ruido gaussiano (Immerkaer, 1996)."""
    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    h, w = g.shape
    s = np.abs(cv2.filter2D(g, -1, k)[1:-1, 1:-1]).sum()
    return float(s * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def denoise(image_bgr: np.ndarray, h: float = 5.0) -> np.ndarray:
    """Medias no locales (color). ``h`` suave para no borrar los rayones."""
    return cv2.fastNlMeansDenoisingColored(image_bgr, None, h, h, 7, 21)


def _cdf(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hist = np.bincount(channel[mask].ravel(), minlength=256).astype(np.float64)
    c = np.cumsum(hist)
    return c / max(c[-1], 1)


def match_histogram(image_bgr: np.ndarray, mask: Optional[np.ndarray],
                    reference_bgr: np.ndarray, reference_mask: Optional[np.ndarray]) -> np.ndarray:
    """Especificación de histograma: la luminancia del auto en ``image`` toma la distribución del auto en ``reference``.

    Se usa en la foto B de un par, con A como referencia, para que ambas
    lleguen a los detectores con el mismo brillo y contraste. Sin máscaras se
    usan las imágenes completas. Si una máscara está (casi) vacía, la imagen
    se devuelve sin cambios.
    """
    # Solo cuentan los píxeles del auto (o toda la imagen si no hay máscara).
    m = mask > 127 if mask is not None else np.ones(image_bgr.shape[:2], bool)
    rm = reference_mask > 127 if reference_mask is not None else np.ones(reference_bgr.shape[:2], bool)
    if m.sum() < MIN_MASK_PIXELS or rm.sum() < MIN_MASK_PIXELS:
        return image_bgr
    # Se trabaja solo con L (luminancia) de LAB, así el color del auto no cambia.
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    ref_L = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    L = lab[:, :, 0]
    # Tabla de correspondencia: cada nivel de B va al nivel de A con la misma
    # probabilidad acumulada (CDF), lo que iguala los histogramas.
    lut = np.clip(np.searchsorted(_cdf(ref_L, rm), _cdf(L, m), side="left"), 0, 255).astype(np.uint8)
    # La tabla se aplica solo dentro del auto; el fondo queda igual.
    lab[:, :, 0] = np.where(m, lut[L], L)
    return np.where(m[..., None], cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), image_bgr)


def clahe_masked(image_bgr: np.ndarray, mask: np.ndarray, clip_limit: float = 2.0,
                 tile_grid_size=(8, 8)) -> np.ndarray:
    """CLAHE sobre L solo dentro del vehículo.

    Primero el fondo se rellena con la luminancia media del auto para no sesgar
    los mosaicos del borde. Sin cambio si la máscara está (casi) vacía.
    """
    m = mask > 127
    if m.sum() < MIN_MASK_PIXELS:
        return image_bgr
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    tmp = L.copy()
    tmp[~m] = int(L[m].mean())
    out = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size)).apply(tmp)
    lab[:, :, 0] = np.where(m, out, L)
    # Fuera de la máscara, los píxeles originales exactos (la ida y vuelta por LAB difiere en uno).
    return np.where(m[..., None], cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), image_bgr)


def flat_background(image_bgr: np.ndarray, mask: np.ndarray, color_rgb=(124, 116, 104),
                    dilate: int = 2, feather: float = 1.5) -> np.ndarray:
    """Reemplaza el fondo por un color plano (por defecto gris neutro, la media de ImageNet).

    La máscara se dilata un poco (no se cortan defensas ni luces) y su borde se
    difumina (sin un borde duro artificial que aprendan los detectores).
    """
    m = (mask > 127).astype(np.uint8)
    if dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    alpha = m.astype(np.float32)
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather)
    alpha = alpha[..., None]
    background = np.empty_like(image_bgr)
    background[:] = tuple(int(c) for c in color_rgb[::-1])
    out = image_bgr.astype(np.float32) * alpha + background.astype(np.float32) * (1 - alpha)
    return out.round().astype(np.uint8)
