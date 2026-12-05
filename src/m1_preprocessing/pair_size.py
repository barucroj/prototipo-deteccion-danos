"""Lleva las fotos A y B de un par a la misma escala (módulo M1 de la tesis).

Si A y B llegan con distinta resolución (dos teléfonos, un archivo reguardado, una
B editada con IA), la mayor se reduce para que ambas tengan el mismo lado largo;
la menor **nunca se amplía**, pues solo agregaría píxeles interpolados. Así un par
"sin cambio" difiere solo en lo que vio la cámara: la textura fina (rayones,
ruido) se ve igual en ambas y los detectores ven el auto a la misma escala.

Se conserva la proporción. Los pares de la misma cámara quedan del mismo tamaño;
si no, coinciden los lados largos. La reducción es geométrica: cajas y máscaras
de M3 están en píxeles de la imagen reducida y el paso (escala, tamaño antes y
después) va a los metadatos de M1.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from src.m1_preprocessing.validation import ImageInfo

STEP_NAME = "igualar_tamano_par"

# Las orientaciones EXIF 5-8 giran 90 grados la imagen guardada.
_ROTATED_ORIENTATIONS = (5, 6, 7, 8)


def upright_size(info: ImageInfo) -> Tuple[int, int]:
    """``(ancho, alto)`` de la foto tras aplicar su orientación EXIF."""
    if info.exif_orientation in _ROTATED_ORIENTATIONS:
        return info.height, info.width
    return info.width, info.height


def pair_max_long_sides(size_a: Tuple[int, int],
                        size_b: Tuple[int, int]) -> Tuple[Optional[int], Optional[int]]:
    """Límite de lado largo para A y para B; ``None`` donde la foto queda igual.

    Solo la foto con el lado largo mayor recibe límite, igual al lado largo de la otra.
    """
    long_a, long_b = max(size_a), max(size_b)
    if long_a > long_b:
        return long_b, None
    if long_b > long_a:
        return None, long_a
    return None, None


def limit_long_side(image_bgr: np.ndarray, max_long_side: Optional[int]) -> Tuple[np.ndarray, Optional[dict]]:
    """Reduce ``image_bgr`` para que su lado largo sea ``max_long_side`` (interpolación por área).

    Devuelve:
        ``(image, step)``; ``step`` es la entrada de metadatos de M1, o ``None``
        (con la misma imagen) si no hace falta reducir.
    """
    if max_long_side is None:
        return image_bgr, None
    if max_long_side < 1:
        raise ValueError(f"max_long_side debe ser >= 1, no {max_long_side}")
    height, width = image_bgr.shape[:2]
    long_side = max(width, height)
    if long_side <= max_long_side:
        return image_bgr, None
    scale = max_long_side / long_side
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    reduced = cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)
    step = {"nombre": STEP_NAME,
            "parametros": {"escala": round(scale, 6), "de": [int(width), int(height)],
                           "a": [int(new_size[0]), int(new_size[1])]}}
    return reduced, step
