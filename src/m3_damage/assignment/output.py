"""Escribe un resultado de M3 en disco: JSON, un PNG de máscara por daño e imagen anotada.

Estructura en ``output_dir`` para una imagen llamada ``car.jpg``::

    car.json            el reporte M3
    car_anotada.jpg     daños y sus partes dibujados sobre la imagen
    masks/car_A-01.png  una máscara binaria (0/255) por daño

Las rutas de máscara en el JSON son relativas a ``output_dir``, así la carpeta se
puede mover completa.
"""

from __future__ import annotations

import json
import os
from typing import Dict

import cv2
import numpy as np

from src.m3_damage.assignment.analyze import ImageAnalysis
from src.m3_damage.assignment.render import draw_analysis

MASKS_SUBDIR = "masks"


def save_analysis(analysis: ImageAnalysis, image_bgr: np.ndarray, output_dir: str, stem: str) -> Dict[str, str]:
    """Escribe el reporte, las máscaras de daño y la imagen anotada.

    Agrega una ruta ``mascara`` a cada daño de ``analysis.report`` antes de escribirlo.

    Argumentos:
        analysis: Resultado de :func:`src.m3_damage.assignment.analyze.analyze_image`.
        image_bgr: La imagen analizada.
        output_dir: Carpeta destino; se crea si falta.
        stem: Nombre base de los archivos (normalmente el de la imagen sin extensión).

    Devuelve:
        ``{"json": ..., "annotated": ...}`` con las rutas escritas.
    """
    os.makedirs(os.path.join(output_dir, MASKS_SUBDIR), exist_ok=True)

    for entry, mask in zip(analysis.report["danos"], analysis.damages.masks):
        relative = f"{MASKS_SUBDIR}/{stem}_{entry['id']}.png"
        cv2.imwrite(os.path.join(output_dir, relative), mask.astype(np.uint8) * 255)
        entry["mascara"] = relative

    json_path = os.path.join(output_dir, f"{stem}.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(analysis.report, handle, indent=2, ensure_ascii=False)

    annotated_path = os.path.join(output_dir, f"{stem}_anotada.jpg")
    cv2.imwrite(annotated_path, draw_analysis(image_bgr, analysis))
    return {"json": json_path, "annotated": annotated_path}
