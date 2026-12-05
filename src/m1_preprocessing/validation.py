"""Validación de entrada de las fotos de un par de renta (módulo M1 de la tesis, RF02).

Se verifica antes de procesar, así un archivo malo se reporta al usuario en vez
de fallar dentro de un detector:

* el archivo es un JPG o PNG real, según su contenido y no su extensión;
* su lado corto mide al menos 800 px; o, si M1 lo lleva a Full HD
  (:func:`validate_full_hd`), es al menos Full HD ("Calidad Full HD") o requiere
  una ampliación menor a x2.

El mínimo lo marcan los detectores, no la cámara: las Mask R-CNN de torchvision
llevan cada imagen a un lado corto de 800 px, así una foto menor solo se
ampliaría y una mayor no pierde nada. Un 1920x1080 fijo rechazaba la mayoría de
las fotos editadas con IA o de mensajería (p. ej. 896x1195) sin beneficio. La
regla no depende de la orientación (solo cuenta el lado corto), así una foto
vertical pasa igual que una horizontal, con o sin rotación EXIF aplicada.

Es la verificación de entrada del sistema, fuera a propósito de
:func:`src.m1_preprocessing.pipeline.preprocess_image`: los datasets de
entrenamiento son de 640x640 y ~1000 px y deben pasar por los pasos ópticos.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from PIL import Image, UnidentifiedImageError

#: Nombre de formato de Pillow -> nombre que ve el usuario.
ALLOWED_FORMATS = {"JPEG": "JPG", "PNG": "PNG"}
#: Lado corto mínimo en píxeles: el lado corto al que redimensionan los detectores.
MIN_SHORT_SIDE = 800

_EXIF_ORIENTATION_TAG = 0x0112


class ImageValidationError(ValueError):
    """Una foto que no se puede analizar. ``str(error)`` es el mensaje para el usuario.

    Argumentos:
        code: Motivo legible por máquina: ``"no_encontrado"``, ``"ilegible"``,
            ``"formato"`` o ``"resolucion"``.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ImageInfo:
    """Lo que el archivo dice de sí mismo, antes de cualquier transformación.

    Argumentos:
        path: El archivo inspeccionado.
        format: ``"JPG"`` o ``"PNG"``.
        width / height: Tamaño guardado en píxeles, es decir, *antes* de la rotación EXIF.
        exif_orientation: Etiqueta de orientación EXIF, 1-8; 1 (derecha) si falta.
    """

    path: str
    format: str
    width: int
    height: int
    exif_orientation: int


def inspect_image(path: str) -> ImageInfo:
    """Lee formato, tamaño y orientación EXIF; rechaza archivos ilegibles o que no sean JPG/PNG."""
    name = os.path.basename(path)
    if not os.path.isfile(path):
        raise ImageValidationError("no_encontrado", f"No se encontró el archivo: {path}")

    try:
        with Image.open(path) as image:
            image.verify()
        # verify() deja inutilizable el objeto de archivo, así que se vuelve a leer el encabezado.
        with Image.open(path) as image:
            pil_format = image.format
            width, height = image.size
            orientation = int(image.getexif().get(_EXIF_ORIENTATION_TAG, 1) or 1)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as error:
        # DecompressionBombError: un archivo diminuto que declara demasiados píxeles (Pillow no lo decodifica).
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
    """``(ancho, alto)`` tras la rotación EXIF: la orientación que ve el usuario."""
    if info.exif_orientation in (5, 6, 7, 8):
        return info.height, info.width
    return info.width, info.height


def full_hd_problem(width: int, height: int, strict: bool, max_upscale: float) -> Optional[str]:
    """Por qué una foto derecha de ``width``x``height`` no puede volverse Full HD; ``None`` si puede.

    La orientación sale del lado más largo: 1920x1080 (horizontal), 1080x1920
    (vertical) o 1080x1080 (cuadrada). Con ``strict`` ("Calidad Full HD") la foto
    debe medir al menos eso, así solo se reduce. Si no, puede ampliarse, pero
    menos que ``max_upscale``: desde x2, tres de cada cuatro píxeles de salida los
    inventaría la interpolación. La escala es la de la foto completa ajustada al
    cuadro (encuadre "full").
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
    """:func:`inspect_image` más :func:`full_hd_problem` sobre el tamaño derecho.

    Lanza:
        ImageValidationError: ``code="resolucion"`` si el tamaño no se acepta.
    """
    info = inspect_image(path)
    problem = full_hd_problem(*upright(info), strict=strict, max_upscale=max_upscale)
    if problem:
        raise ImageValidationError("resolucion", f"{os.path.basename(path)}: {problem}")
    return info


def validate_image(path: str, min_short_side: int = MIN_SHORT_SIDE) -> ImageInfo:
    """:func:`inspect_image` más la verificación de tamaño mínimo (lado corto).

    Lanza:
        ImageValidationError: con ``code`` igual a la primera regla que falló.
    """
    info = inspect_image(path)
    if min(info.width, info.height) < min_short_side:
        raise ImageValidationError(
            "resolucion",
            f"{os.path.basename(path)}: tamaño {info.width}×{info.height} insuficiente; "
            f"el lado menor debe medir al menos {min_short_side} píxeles.")
    return info
