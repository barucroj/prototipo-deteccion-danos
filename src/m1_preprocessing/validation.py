"""Input validation for the photos of a rental pair (thesis module M1, RF02).

Checked before anything is processed, so a bad file is reported to the user
instead of failing somewhere inside a detector:

* the file is a real JPG or PNG — decided from its content, not its extension;
* its short side is at least 800 px; or, when M1 brings it to Full HD
  (:func:`validate_full_hd`), it is at least Full HD ("Calidad Full HD") or
  needs an enlargement smaller than x2.

The minimum follows the detectors, not the camera: the Mask R-CNN models of
torchvision rescale every image to a short side of 800 px, so a smaller photo
would only be upsampled, while anything above it loses nothing. A fixed
1920x1080 rejected most AI-edited and messaging-app photos (e.g. 896x1195)
without any benefit. The rule is orientation-free (only the short side counts),
so a portrait photo passes like a landscape one and the result does not depend
on whether the EXIF rotation was applied yet.

This is the system's entry check, on purpose kept out of
:func:`src.m1_preprocessing.pipeline.preprocess_image`: the training datasets
are 640x640 and ~1000 px images and must still go through the optical steps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from PIL import Image, UnidentifiedImageError

#: Pillow format name -> the name shown to the user.
ALLOWED_FORMATS = {"JPEG": "JPG", "PNG": "PNG"}
#: Minimum short side in pixels: the short side the detectors resize to.
MIN_SHORT_SIDE = 800

_EXIF_ORIENTATION_TAG = 0x0112


class ImageValidationError(ValueError):
    """A photo that cannot be analyzed. ``str(error)`` is the message for the user.

    Args:
        code: Machine-readable reason: ``"no_encontrado"``, ``"ilegible"``,
            ``"formato"`` or ``"resolucion"``.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageInfo:
    """What the file says about itself, before any transformation.

    Args:
        path: The file that was inspected.
        format: ``"JPG"`` or ``"PNG"``.
        width / height: Stored pixel size, i.e. *before* the EXIF rotation.
        exif_orientation: EXIF orientation tag, 1-8; 1 (upright) when absent.
    """

    path: str
    format: str
    width: int
    height: int
    exif_orientation: int


def inspect_image(path: str) -> ImageInfo:
    """Read format, size and EXIF orientation; reject unreadable or non JPG/PNG files."""
    name = os.path.basename(path)
    if not os.path.isfile(path):
        raise ImageValidationError("no_encontrado", f"No se encontró el archivo: {path}")

    try:
        with Image.open(path) as image:
            image.verify()
        # verify() leaves the file object unusable, so the header is read again.
        with Image.open(path) as image:
            pil_format = image.format
            width, height = image.size
            orientation = int(image.getexif().get(_EXIF_ORIENTATION_TAG, 1) or 1)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
        # DecompressionBombError: a tiny file declaring far too many pixels (Pillow refuses to decode it).
        raise ImageValidationError(
            "ilegible", f"{name}: el archivo no es una imagen válida o está dañado.") from error

    if pil_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            "formato",
            f"{name}: formato {pil_format or 'desconocido'} no admitido; "
            f"se aceptan {' y '.join(sorted(ALLOWED_FORMATS.values()))}.")

    if not 1 <= orientation <= 8:
        orientation = 1
    return ImageInfo(path=path, format=ALLOWED_FORMATS[pil_format], width=width, height=height,
                     exif_orientation=orientation)


def upright(info: ImageInfo) -> tuple:
    """``(width, height)`` after the EXIF rotation: the orientation the user sees."""
    if info.exif_orientation in (5, 6, 7, 8):
        return info.height, info.width
    return info.width, info.height


def full_hd_problem(width: int, height: int, strict: bool, max_upscale: float) -> Optional[str]:
    """Why an upright ``width``x``height`` photo cannot become Full HD; ``None`` if it can.

    The orientation comes from the longest side: 1920x1080 (horizontal),
    1080x1920 (vertical) or 1080x1080 (square). With ``strict`` ("Calidad Full
    HD") the photo must be at least that size, so it is only ever reduced.
    Otherwise it may be enlarged, but by less than ``max_upscale``: from x2 on
    three out of four output pixels would be made up by the interpolation.
    The scale is that of the whole photo fitted into the frame (framing "full").
    """
    from src.m1_preprocessing.full_hd import fhd_size, orientation_from_size

    orientation = orientation_from_size(width, height)
    target_w, target_h = fhd_size(orientation)
    if strict and (width < target_w or height < target_h):
        return (f"tamaño {width}×{height} menor a Full HD; con «Calidad Full HD» una foto {orientation} "
                f"debe medir al menos {target_w}×{target_h}.")
    scale = min(target_w / width, target_h / height)
    if scale >= max_upscale:
        return (f"tamaño {width}×{height} demasiado pequeño; llevarla a Full HD ({target_w}×{target_h}) "
                f"la ampliaría ×{scale:.2f} y se aceptan ampliaciones menores a ×{max_upscale:g}, "
                f"porque los detalles serían inventados.")
    return None


def validate_full_hd(path: str, strict: bool, max_upscale: float) -> ImageInfo:
    """:func:`inspect_image` plus :func:`full_hd_problem` on the upright size.

    Raises:
        ImageValidationError: ``code="resolucion"`` when the size is not accepted.
    """
    info = inspect_image(path)
    problem = full_hd_problem(*upright(info), strict=strict, max_upscale=max_upscale)
    if problem:
        raise ImageValidationError("resolucion", f"{os.path.basename(path)}: {problem}")
    return info


def validate_image(path: str, min_short_side: int = MIN_SHORT_SIDE) -> ImageInfo:
    """:func:`inspect_image` plus the minimum-size check (short side).

    Raises:
        ImageValidationError: with ``code`` set to the first rule that failed.
    """
    info = inspect_image(path)
    if min(info.width, info.height) < min_short_side:
        raise ImageValidationError(
            "resolucion",
            f"{os.path.basename(path)}: tamaño {info.width}×{info.height} insuficiente; "
            f"el lado menor debe medir al menos {min_short_side} píxeles.")
    return info
