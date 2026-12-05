"""Convierte los reportes de M3 y M4 en lo que muestra la interfaz web. Sin Streamlit ni torch.

Separado de :mod:`src.app.streamlit_app` para probar tablas y conteos con
diccionarios simples.
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple

import cv2
import numpy as np

#: Nombre de clase de CarDD -> etiqueta para el usuario.
DAMAGE_LABELS = {
    "dent": "Golpe",
    "scratch": "Rayón",
    "crack": "Fisura",
    "glass shatter": "Cristal roto",
    "lamp broken": "Faro roto",
    "tire flat": "Llanta ponchada",
}
#: Estado de M4 -> etiqueta para el usuario.
STATE_LABELS = {"nuevo": "Nuevo", "preexistente": "Preexistente", "no_visible": "No visible"}
UNASSIGNED = "Sin parte asignada"


def damage_label(tipo: str) -> str:
    return DAMAGE_LABELS.get(tipo, tipo)


def damage_rows(report: dict) -> List[dict]:
    """Una fila por daño de un reporte M3, para una tabla."""
    rows = []
    for dano in report["danos"]:
        rows.append({
            "ID": dano["id"],
            "Tipo": damage_label(dano["tipo"]),
            "Confianza": round(dano["confianza"], 2),
            "Parte": f"{dano['parte']} ({dano['parte_id']})" if dano["parte"] else UNASSIGNED,
            "Solapamiento": round(dano["solapamiento"], 2),
            "Área (px)": dano["area_px"],
            "Fusiona": ", ".join(dano.get("fusionados") or []),
        })
    return rows


def part_rows(report: dict) -> List[dict]:
    """Una fila por instancia de parte de un reporte M3."""
    return [{"ID": p["id"], "Parte": p["clase_parte"], "Confianza": round(p["confianza"], 2),
             "Área (px)": p["area_px"]} for p in report["partes"]]


def comparison_rows(report: dict) -> List[dict]:
    """Una fila por daño de un reporte M4, los nuevos primero."""
    order = list(STATE_LABELS)
    rows = []
    for dano in sorted(report["danos"], key=lambda d: order.index(d["estado"])):
        rows.append({
            "Estado": STATE_LABELS[dano["estado"]],
            "Tipo": damage_label(dano["tipo"]),
            "Parte": dano["parte"] or UNASSIGNED,
            "Confianza": round(dano["confianza"], 2),
            "ID A": dano["id_a"] or "—",
            "ID B": dano["id_b"] or "—",
            "Distancia": dano["distancia"],
            "Pareja bajo el umbral": "Sí" if dano.get("histeresis") else "No",
            "Revisar": "Sí" if dano["requiere_revision"] else "No",
        })
    return rows


def uploads_key(upload_a, upload_b) -> Optional[Tuple[str, str]]:
    """Identidad del par subido; ``None`` salvo que ambas fotos estén cargadas.

    Un resultado guardado pertenece a las fotos con que se calculó. Si esta clave
    cambia (foto reemplazada, quitada o rechazada) el resultado ya no se muestra;
    si no, pasaría por el resultado de las fotos nuevas.
    """
    if upload_a is None or upload_b is None:
        return None
    return upload_a.file_id, upload_b.file_id


def thumbnail(data: bytes, max_side: int = 360) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    """Vista previa RGB pequeña y derecha de una foto subida, y su ``(ancho, alto)`` derecho.

    Se muestra bajo cada cargador para que el usuario vea qué foto subió antes de
    analizar. ``None`` si los bytes no son una imagen legible (el análisis
    reporta ese caso con su propio mensaje).
    """
    from io import BytesIO

    from PIL import Image, ImageOps

    try:
        with Image.open(BytesIO(data)) as image:
            upright = ImageOps.exif_transpose(image)
            size = upright.size
            upright.thumbnail((max_side, max_side))
            return np.asarray(upright.convert("RGB")), size
    except Exception:  # noqa: BLE001 - any unreadable upload just gets no preview
        return None


def orientation_label(width: int, height: int) -> str:
    """Cómo se muestra al usuario la orientación de una foto de ``width``x``height``."""
    return "vertical" if height > width else "horizontal" if width > height else "cuadrada"


def to_display(image_bgr: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Copia RGB no mayor que ``max_side``: una foto de 12 MP tarda en enviarse al navegador."""
    height, width = image_bgr.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        image_bgr = cv2.resize(image_bgr, (int(round(width * scale)), int(round(height * scale))),
                               interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


#: Nombres de las secciones del reporte del par (``PairResult.to_json``); otras claves se humanizan.
REPORT_SECTIONS = {
    "m4": "Comparación A ↔ B (M4)", "A": "Imagen A", "B": "Imagen B",
    "m1": "Preparación de la foto (M1)", "m3": "Partes y daños (M2 · M3)", "segundos": "Tiempos (s)",
}


def report_label(key: str) -> str:
    """Cómo se muestra una clave del reporte JSON: su nombre de sección o la clave con espacios."""
    return REPORT_SECTIONS.get(key) or key.replace("_", " ").capitalize()


def report_value(value) -> str:
    """Un valor del reporte JSON como texto: Sí/No, números redondeados, listas en línea, ``—`` si está vacío."""
    if value is None or value == "" or value == []:
        return "—"
    if isinstance(value, bool):
        return "Sí" if value else "No"
    if isinstance(value, float):
        return f"{round(value, 4):g}"
    if isinstance(value, list) and all(not isinstance(v, (dict, list)) for v in value):
        return ", ".join(report_value(v) for v in value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def is_table(value) -> bool:
    """Una lista de registros: se muestra como tabla en vez de lista clave-valor."""
    return isinstance(value, list) and any(isinstance(v, dict) for v in value)


def report_fields(data: dict) -> List[Tuple[str, str]]:
    """Campos simples de un objeto del reporte (sin objetos anidados ni listas de registros), como (etiqueta, texto)."""
    return [(report_label(k), report_value(v)) for k, v in data.items()
            if not isinstance(v, dict) and not is_table(v)]


def report_table(items: list) -> List[dict]:
    """Filas de una lista de registros; cada celda como texto para que los tipos mixtos no rompan la tabla."""
    return [{report_label(k): report_value(v) for k, v in item.items()} if isinstance(item, dict)
            else {"Valor": report_value(item)} for item in items]
