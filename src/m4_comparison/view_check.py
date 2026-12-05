"""Verifica que las fotos A y B muestren la misma vista del auto (módulo M4 de la tesis).

M4 compara posiciones, así dos fotos sin relación darían un reporte de aspecto
válido lleno de daños "nuevos" falsos. Antes de comparar se emparejan puntos
clave SIFT entre las fotos y se ajusta una homografía con RANSAC:

* ``puntos`` cuenta las coincidencias que concuerdan con ella;
* ``solape`` es el IoU en B entre el auto de B y el auto de A movido por ella, lo
  que separa la misma vista de dos tomas que solo comparten un panel.

Solo se usan puntos sobre el auto (la unión de las máscaras de partes de M2),
porque en un lote de renta el fondo es el mismo para todos los autos.

Esto no prueba que sea el mismo vehículo: dos unidades idénticas podrían pasar.
Los umbrales no están calibrados: aún no hay pares A/B reales.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

#: Mínimo de coincidencias consistentes con una homografía.
DEFAULT_MIN_VIEW_POINTS = 40
#: IoU mínimo entre las regiones del auto en A y B.
DEFAULT_MIN_VIEW_OVERLAP = 0.5

#: Lado más largo usado en la verificación; basta para SIFT y no depende del tamaño de la foto.
MAX_SIDE = 1000
MAX_KEYPOINTS = 2000
RATIO_TEST = 0.75
RANSAC_PIXELS = 5.0
MIN_MATCHES_FOR_HOMOGRAPHY = 8


@dataclass(frozen=True)
class ViewCheck:
    """Resultado de la verificación, guardado en el reporte M4 como ``verificacion_vista``."""

    comparable: bool
    puntos: int
    solape: float
    umbral_puntos: int
    umbral_solape: float

    def to_json(self) -> dict:
        return asdict(self)


def car_region(part_masks: np.ndarray, height: int, width: int) -> np.ndarray:
    """Unión de las máscaras de partes (N, H, W); vacía si M2 no halló partes."""
    if len(part_masks) == 0:
        return np.zeros((height, width), dtype=bool)
    return part_masks.any(axis=0)


def _prepare(image_bgr: np.ndarray, region: np.ndarray):
    """Imagen en grises y máscara 0/255, con el lado más largo a lo más ``MAX_SIDE``."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = region.astype(np.uint8) * 255
    scale = MAX_SIDE / max(gray.shape)
    if scale < 1:
        size = (int(round(gray.shape[1] * scale)), int(round(gray.shape[0] * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return gray, mask


def _fit_homography(points_a, descriptors_a, points_b, descriptors_b):
    """Homografía de A a B y su número de inliers; ``(None, 0)`` si no hay."""
    if descriptors_a is None or descriptors_b is None or len(points_a) < 2 or len(points_b) < 2:
        return None, 0
    pairs = cv2.BFMatcher().knnMatch(descriptors_a, descriptors_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO_TEST * p[1].distance]
    if len(good) < MIN_MATCHES_FOR_HOMOGRAPHY:
        return None, 0
    source = np.float32([points_a[m.queryIdx].pt for m in good])
    target = np.float32([points_b[m.trainIdx].pt for m in good])
    homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, RANSAC_PIXELS)
    if homography is None:
        return None, 0
    return homography, int(inliers.sum())


def check_same_view(image_a: np.ndarray, image_b: np.ndarray, region_a: np.ndarray, region_b: np.ndarray,
                    min_points: int = DEFAULT_MIN_VIEW_POINTS,
                    min_overlap: float = DEFAULT_MIN_VIEW_OVERLAP) -> ViewCheck:
    """Decide si A y B se pueden comparar.

    Argumentos:
        image_a / image_b: Imágenes BGR.
        region_a / region_b: Máscaras booleanas del auto, ver :func:`car_region`.
        min_points / min_overlap: Ambos deben alcanzarse.
    """
    gray_a, mask_a = _prepare(image_a, region_a)
    gray_b, mask_b = _prepare(image_b, region_b)

    sift = cv2.SIFT_create(MAX_KEYPOINTS)
    points_a, descriptors_a = sift.detectAndCompute(gray_a, mask_a)
    points_b, descriptors_b = sift.detectAndCompute(gray_b, mask_b)
    homography, points = _fit_homography(points_a, descriptors_a, points_b, descriptors_b)

    overlap = 0.0
    if homography is not None:
        moved = cv2.warpPerspective(mask_a, homography, gray_b.shape[::-1], flags=cv2.INTER_NEAREST) > 0
        target = mask_b > 0
        union = np.count_nonzero(moved | target)
        overlap = round(np.count_nonzero(moved & target) / union, 4) if union else 0.0

    comparable = bool(points >= min_points and overlap >= min_overlap)
    return ViewCheck(comparable, points, float(overlap), min_points, min_overlap)
