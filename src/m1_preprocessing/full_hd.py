"""Bring any photo to exact Full HD without distorting it (thesis module M1).

The orientation is inferred from the photo itself, comparing its sides
(after the EXIF rotation):

* Portrait photo (height > width) -> 1080x1920 (width x height).
* Landscape photo (width > height) -> 1920x1080.
* Square photo (width == height) -> 1080x1080.

The scale is uniform, so the image is never stretched. Two framings:

* ``"vehicle"``: the largest window with the target aspect ratio that fits in
  the photo, centered on the vehicle box (plus margin). Almost never adds
  bands and spends the output pixels on the car. Used at inference.
* ``"full"``: the whole photo, scaled to fit and centered, with bands of the
  background color. Nothing is cut, so every annotation survives: used for
  training data (close-ups where no vehicle is detected, e.g. CarDD).

Smaller photos are enlarged, but only up to :data:`MAX_UPSCALE`. An
enlargement by ``s`` has only ``1/s**2`` of its pixels backed by a camera
sample; at ``s = 2`` that is 25 % and the whole upper octave of spatial
frequencies (the 1-2 px detail where fine scratches live) is empty, i.e.
entirely made up by the interpolation. Beyond that the photo is rejected
instead: the "Full HD" would be invented, not measured. For a whole-frame
photo the limit means a short side of at least 540 px (960x540).

Every call returns the 2x3 affine matrix original -> output so boxes, masks
and annotations can be moved between both coordinate systems.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

FHD_LONG = 1920
FHD_SHORT = 1080
#: Largest accepted enlargement factor (see the module docstring).
MAX_UPSCALE = 2.0
STEP_NAME = "full_hd"


def orientation_from_size(width: int, height: int) -> str:
    """``"vertical"`` (taller than wide), ``"horizontal"`` (wider than tall) or ``"cuadrada"``."""
    if height > width:
        return "vertical"
    if width > height:
        return "horizontal"
    return "cuadrada"


def orientation_of(image: np.ndarray) -> str:
    """Orientation of an (H, W[, C]) image; see :func:`orientation_from_size`."""
    h, w = image.shape[:2]
    return orientation_from_size(w, h)


def fhd_size(orientation: str, long: int = FHD_LONG, short: int = FHD_SHORT) -> Tuple[int, int]:
    """Output ``(width, height)``: 1080x1920 vertical, 1920x1080 horizontal, 1080x1080 square."""
    if orientation == "vertical":
        return short, long
    if orientation == "cuadrada":
        return short, short
    return long, short


def window(img_w: int, img_h: int, box: Optional[Sequence[float]], tw: int, th: int,
           margin: float = 0.08, framing: str = "vehicle") -> Tuple[float, float, float, float]:
    """Region ``(x0, y0, x1, y1)`` of the photo that becomes the output.

    It may extend past the photo (then the output gets bands): in ``"full"``
    framing whenever the aspect ratios differ, in ``"vehicle"`` framing only
    when the car plus margin does not fit in the largest inner window.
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
    """Affine 2x3 original -> output (uniform scale + translation) and its scale."""
    x0, y0, x1, y1 = win
    s = min(tw / (x1 - x0), th / (y1 - y0))
    ox = (tw - s * (x1 - x0)) / 2 - s * x0
    oy = (th - s * (y1 - y0)) / 2 - s * y0
    return np.array([[s, 0, ox], [0, s, oy]], np.float64), float(s)


def warp(image: np.ndarray, matrix: np.ndarray, scale: float, tw: int, th: int,
         is_mask: bool = False, fill_rgb=(124, 116, 104)) -> np.ndarray:
    """Apply :func:`affine`. Reductions use area interpolation (antialiasing), enlargements bicubic.

    Masks (uint8 {0, 255} or bool) are warped linearly and thresholded at 50 %.
    """
    if is_mask:
        src = image.astype(np.uint8) * (255 if image.dtype == bool else 1)
        out = cv2.warpAffine(src, matrix, (tw, th), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return ((out > 127) * 255).astype(np.uint8)
    border = tuple(int(c) for c in fill_rgb[::-1]) if image.ndim == 3 else int(np.mean(fill_rgb))
    if scale < 1:
        # warpAffine has no INTER_AREA: reduce with resize, then translate.
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        shift = np.array([[1, 0, matrix[0, 2]], [0, 1, matrix[1, 2]]], np.float64)
        return cv2.warpAffine(small, shift, (tw, th), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    return cv2.warpAffine(image, matrix, (tw, th), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def plan(image_shape: Tuple[int, int], box=None,
         framing: str = "vehicle", margin: float = 0.08, long: int = FHD_LONG,
         short: int = FHD_SHORT) -> dict:
    """Decide the Full HD transformation of an image of ``image_shape`` (H, W) without applying it.

    Returns:
        The metadata step parameters: ``tam_salida``, ``orientacion``,
        ``encuadre``, ``ventana_xyxy``, ``escala``, ``ampliada``, ``bandas``
        and ``afin_original_a_salida`` (2x3, as nested lists).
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
    """xyxy boxes (N, 4) from original to output pixels, clipped to the output."""
    m = np.array(params["afin_original_a_salida"], np.float64)
    tw, th = params["tam_salida"]
    out = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    out[:, [0, 2]] = out[:, [0, 2]] * m[0, 0] + m[0, 2]
    out[:, [1, 3]] = out[:, [1, 3]] * m[1, 1] + m[1, 2]
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, tw)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, th)
    return out
