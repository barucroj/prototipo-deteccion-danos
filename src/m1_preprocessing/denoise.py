"""Eliminación de ruido por medias no locales (``cv2.fastNlMeansDenoisingColored``).

Herramienta aparte para limpiar una carpeta de fotos antes de etiquetarlas o
revisarlas. **No** es parte del pipeline (``pipeline.py``, el orquestador y el
entrenador no la llaman) y no sube la resolución: la salida tiene el mismo
tamaño, con menos ruido de sensor o JPEG.

    ./venv_cuda/Scripts/python.exe -m src.m1_preprocessing.denoise <input_dir> <output_dir>
        [--h 5] [--h-color 5] [--template 7] [--search 21] [--quality 95]

Las imágenes se cargan derechas (con la orientación EXIF, ver ``load_image``) y
se escriben con el mismo nombre; el bloque EXIF no se copia.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

from src.m1_preprocessing.pipeline import load_image

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class DenoiseParams:
    """Argumentos de ``cv2.fastNlMeansDenoisingColored``.

    ``h`` filtra la luminancia y ``h_color`` los canales de color; valores altos
    quitan más ruido y más detalle fino (los rayones delgados son detalle fino).
    Los tamaños de ventana deben ser impares.
    """

    h: float = 5.0
    h_color: float = 5.0
    template_window: int = 7
    search_window: int = 21

    def validate(self) -> None:
        if self.h < 0 or self.h_color < 0:
            raise ValueError("h y h_color deben ser >= 0")
        for name in ("template_window", "search_window"):
            value = getattr(self, name)
            if value < 1 or value % 2 == 0:
                raise ValueError(f"{name} debe ser impar y >= 1, no {value}")


def denoise_image(image_bgr: np.ndarray, params: Optional[DenoiseParams] = None) -> np.ndarray:
    """Quita ruido a una imagen BGR uint8 (H, W, 3); devuelve una imagen nueva del mismo tamaño."""
    params = params or DenoiseParams()
    params.validate()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError(f"se esperaba una imagen BGR uint8 (H, W, 3), no {image_bgr.shape} "
                         f"{image_bgr.dtype}")
    return cv2.fastNlMeansDenoisingColored(
        image_bgr, None, params.h, params.h_color, params.template_window, params.search_window)


def list_images(input_dir: str) -> List[str]:
    """Archivos JPG/PNG directamente en ``input_dir`` (sin recursión), ordenados por nombre."""
    return sorted(os.path.join(input_dir, name) for name in os.listdir(input_dir)
                  if os.path.isfile(os.path.join(input_dir, name))
                  and name.lower().endswith(IMAGE_EXTENSIONS))


def denoise_folder(input_dir: str, output_dir: str, params: Optional[DenoiseParams] = None,
                   jpeg_quality: int = 95, verbose: bool = True) -> List[str]:
    """Quita ruido a cada imagen de ``input_dir`` hacia ``output_dir``; devuelve las rutas escritas."""
    params = params or DenoiseParams()
    params.validate()
    os.makedirs(output_dir, exist_ok=True)
    written = []
    paths = list_images(input_dir)
    for i, path in enumerate(paths, 1):
        start = time.perf_counter()
        image, _ = load_image(path)
        result = denoise_image(image, params)
        out_path = os.path.join(output_dir, os.path.basename(path))
        ext = os.path.splitext(out_path)[1].lower()
        flags = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in (".jpg", ".jpeg") else []
        ok, encoded = cv2.imencode(ext if ext != ".jpeg" else ".jpg", result, flags)
        if not ok:
            raise RuntimeError(f"no se pudo codificar {out_path}")
        encoded.tofile(out_path)  # también funciona con rutas no ASCII en Windows
        written.append(out_path)
        if verbose:
            h, w = result.shape[:2]
            print(f"[{i}/{len(paths)}] {os.path.basename(path)} {w}x{h} "
                  f"{time.perf_counter() - start:.1f} s", flush=True)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    defaults = DenoiseParams()
    parser.add_argument("--h", type=float, default=defaults.h)
    parser.add_argument("--h-color", type=float, default=defaults.h_color)
    parser.add_argument("--template", type=int, default=defaults.template_window)
    parser.add_argument("--search", type=int, default=defaults.search_window)
    parser.add_argument("--quality", type=int, default=95, help="calidad JPEG de salida")
    args = parser.parse_args(argv)
    params = DenoiseParams(args.h, args.h_color, args.template, args.search)
    written = denoise_folder(args.input_dir, args.output_dir, params, args.quality)
    print(f"{len(written)} imagenes en {args.output_dir}")
    print(f"parametros: {asdict(params)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
