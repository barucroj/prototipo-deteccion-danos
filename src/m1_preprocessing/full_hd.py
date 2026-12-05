"""Lleva cualquier foto a Full HD exacto sin deformarla (módulo M1 de la tesis).

La orientación se deduce de la propia foto, comparando sus lados (tras la
rotación EXIF):

* Foto vertical (alto > ancho) -> 1080x1920 (ancho x alto).
* Foto horizontal (ancho > alto) -> 1920x1080.
* Foto cuadrada (ancho == alto) -> 1080x1080.

La escala es uniforme, así la imagen nunca se estira. Dos encuadres:

* ``"vehicle"``: la ventana más grande con la proporción destino que cabe en la
  foto, centrada en la caja del vehículo (más margen). Casi nunca agrega bandas
  y dedica los píxeles al auto. Se usa en inferencia.
* ``"full"``: la foto completa, escalada para caber y centrada, con bandas del
  color de fondo. No se corta nada y todas las anotaciones sobreviven: se usa
  para datos de entrenamiento (acercamientos sin vehículo detectado, p. ej. CarDD).

Las fotos menores se amplían, pero solo hasta :data:`MAX_UPSCALE`. Al ampliar
por ``s``, solo ``1/s**2`` de los píxeles vienen de la cámara; con ``s = 2`` es
el 25 % y la octava superior de frecuencias (el detalle de 1-2 px donde viven los
rayones finos) la inventa la interpolación. Más allá, la foto se rechaza: el
"Full HD" sería inventado, no medido. Para una foto completa el límite es un
lado corto de al menos 540 px (960x540).

Cada llamada devuelve la matriz afín 2x3 original -> salida para mover cajas,
máscaras y anotaciones entre ambos sistemas de coordenadas.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

FHD_LONG = 1920
FHD_SHORT = 1080
#: Factor máximo de ampliación aceptado (ver el docstring del módulo).
MAX_UPSCALE = 2.0
STEP_NAME = "full_hd"


def orientation_from_size(width: int, height: int) -> str:
    """``"vertical"`` (más alta que ancha), ``"horizontal"`` (más ancha que alta) o ``"cuadrada"``."""
    if height > width:
        return "vertical"
    if width > height:
        return "horizontal"
    return "cuadrada"


def orientation_of(image: np.ndarray) -> str:
    """Orientación de una imagen (H, W[, C]); ver :func:`orientation_from_size`."""
    h, w = image.shape[:2]
    return orientation_from_size(w, h)


def fhd_size(orientation: str, long: int = FHD_LONG, short: int = FHD_SHORT) -> Tuple[int, int]:
    """``(ancho, alto)`` de salida: 1080x1920 vertical, 1920x1080 horizontal, 1080x1080 cuadrada."""
    if orientation == "vertical":
        return short, long
    if orientation == "cuadrada":
        return short, short
    return long, short


def window(img_w: int, img_h: int, box: Optional[Sequence[float]], tw: int, th: int,
           margin: float = 0.08, framing: str = "vehicle") -> Tuple[float, float, float, float]:
    """Región ``(x0, y0, x1, y1)`` de la foto que se vuelve la salida.

    Puede salir de la foto (y la salida lleva bandas): con encuadre ``"full"``
    cuando las proporciones difieren; con ``"vehicle"`` solo si el auto con su
    margen no cabe en la ventana interior más grande.
    """
    ar = tw / th
    if framing == "full" or box is None:
        w = max(img_w, img_h * ar)
        h = w / ar
        return (img_w - w) / 2, (img_h - h) / 2, (img_w + w) / 2, (img_h + h) / 2
    x1, y1, x2, y2 = box
    bw, bh = (x2 - x1) * (1 + 2 * margin), (y2 - y1) * (1 + 2 * margin)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = min(img_w, img_h * ar)
    h = w / ar
    if bw > w or bh > h:
        w = max(bw, bh * ar)
        h = w / ar
    x0 = float(np.clip(cx - w / 2, min(0, img_w - w), max(0, img_w - w)))
    y0 = float(np.clip(cy - h / 2, min(0, img_h - h), max(0, img_h - h)))
    return x0, y0, x0 + w, y0 + h


def affine(win: Sequence[float], tw: int, th: int) -> Tuple[np.ndarray, float]:
    """Afín 2x3 original -> salida (escala uniforme + traslación) y su escala."""
    x0, y0, x1, y1 = win
    s = min(tw / (x1 - x0), th / (y1 - y0))
    ox = (tw - s * (x1 - x0)) / 2 - s * x0
    oy = (th - s * (y1 - y0)) / 2 - s * y0
    return np.array([[s, 0, ox], [0, s, oy]], np.float64), float(s)


def warp(image: np.ndarray, matrix: np.ndarray, scale: float, tw: int, th: int,
         is_mask: bool = False, fill_rgb=(124, 116, 104)) -> np.ndarray:
    """Aplica :func:`affine`. Las reducciones usan interpolación por área (antialiasing); las ampliaciones, bicúbica.

    Las máscaras (uint8 {0, 255} o bool) se transforman linealmente y se umbralizan al 50 %.
    """
    if is_mask:
        src = image.astype(np.uint8) * (255 if image.dtype == bool else 1)
        out = cv2.warpAffine(src, matrix, (tw, th), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return ((out > 127) * 255).astype(np.uint8)
    border = tuple(int(c) for c in fill_rgb[::-1]) if image.ndim == 3 else int(np.mean(fill_rgb))
    if scale < 1:
        # warpAffine no tiene INTER_AREA: se reduce con resize y luego se traslada.
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        shift = np.array([[1, 0, matrix[0, 2]], [0, 1, matrix[1, 2]]], np.float64)
        return cv2.warpAffine(small, shift, (tw, th), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return cv2.warpAffine(image, matrix, (tw, th), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def plan(image_shape: Tuple[int, int], box=None,
         framing: str = "vehicle", margin: float = 0.08, long: int = FHD_LONG,
         short: int = FHD_SHORT) -> dict:
    """Decide la transformación Full HD de una imagen de forma ``image_shape`` (H, W) sin aplicarla.

    Devuelve:
        Los parámetros del paso para los metadatos: ``tam_salida``, ``orientacion``,
        ``encuadre``, ``ventana_xyxy``, ``escala``, ``ampliada``, ``bandas`` y
        ``afin_original_a_salida`` (2x3, como listas anidadas).
    """
    h, w = image_shape[:2]
    orientation = orientation_from_size(w, h)
    tw, th = fhd_size(orientation, long, short)
    used = framing if box is not None else "full"
    win = window(w, h, box, tw, th, margin, used)
    matrix, s = affine(win, tw, th)
    corners = matrix @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]], np.float64)
    bands = bool(corners[0].min() > 0.5 or corners[1].min() > 0.5
                 or corners[0].max() < tw - 0.5 or corners[1].max() < th - 0.5)
    return {"tam_salida": [tw, th], "orientacion": orientation, "encuadre": used,
            "ventana_xyxy": [round(float(v), 1) for v in win], "escala": round(s, 6),
            "ampliada": bool(s > 1.0), "bandas": bands,
            "afin_original_a_salida": [[round(float(v), 6) for v in row] for row in matrix]}


def apply_plan(image: np.ndarray, params: dict, is_mask: bool = False, fill_rgb=(124, 116, 104)) -> np.ndarray:
    tw, th = params["tam_salida"]
    return warp(image, np.array(params["afin_original_a_salida"], np.float64), params["escala"], tw, th,
                is_mask=is_mask, fill_rgb=fill_rgb)


def transform_boxes(boxes: np.ndarray, params: dict) -> np.ndarray:
    """Cajas xyxy (N, 4) de píxeles originales a píxeles de salida, recortadas a la salida."""
    m = np.array(params["afin_original_a_salida"], np.float64)
    tw, th = params["tam_salida"]
    out = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    out[:, [0, 2]] = out[:, [0, 2]] * m[0, 0] + m[0, 2]
    out[:, [1, 3]] = out[:, [1, 3]] * m[1, 1] + m[1, 2]
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, tw)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, th)
    return out
