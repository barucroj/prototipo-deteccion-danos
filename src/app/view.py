"""Turn M3 and M4 reports into what the web interface shows. No Streamlit, no torch.

Kept apart from :mod:`src.app.streamlit_app` so the tables and counts are
tested with plain dicts.
"""

from __future__ import annotations

import json
from typing import List, Optional, Tuple

import cv2
import numpy as np

#: CarDD class name -> label shown to the user.
DAMAGE_LABELS = {
    "dent": "Golpe",
    "scratch": "Rayón",
    "crack": "Fisura",
    "glass shatter": "Cristal roto",
    "lamp broken": "Faro roto",
    "tire flat": "Llanta ponchada",
}
#: M4 state -> label shown to the user.
STATE_LABELS = {"nuevo": "Nuevo", "preexistente": "Preexistente", "no_visible": "No visible"}
UNASSIGNED = "Sin parte asignada"


def damage_label(tipo: str) -> str:
    return DAMAGE_LABELS.get(tipo, tipo)


def damage_rows(report: dict) -> List[dict]:
    """One row per damage of an M3 report, for a table."""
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
    """One row per part instance of an M3 report."""
    return [{"ID": p["id"], "Parte": p["clase_parte"], "Confianza": round(p["confianza"], 2),
             "Área (px)": p["area_px"]} for p in report["partes"]]


def comparison_rows(report: dict) -> List[dict]:
    """One row per damage of an M4 report, the new ones first."""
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
    """Identity of the uploaded pair; ``None`` unless both photos are loaded.

    A stored result belongs to the uploads it was computed from: when this key
    changes (a photo replaced, removed or rejected by the uploader) the result
    must not be shown any more, or it would pass for the result of the new photos.
    """
    if upload_a is None or upload_b is None:
        return None
    return upload_a.file_id, upload_b.file_id


def thumbnail(data: bytes, max_side: int = 360) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    """Small upright RGB preview of an uploaded photo and its upright ``(width, height)``.

    Shown under each uploader so the user sees which photo was loaded before
    analyzing. ``None`` when the bytes are not a readable image (the analysis
    reports that case with its own message).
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
    """How the orientation of a ``width``x``height`` photo is shown to the user."""
    return "vertical" if height > width else "horizontal" if width > height else "cuadrada"


def to_display(image_bgr: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """RGB copy no larger than ``max_side``: a 12 MP photo is slow to send to the browser."""
    height, width = image_bgr.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        image_bgr = cv2.resize(image_bgr, (int(round(width * scale)), int(round(height * scale))),
                               interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


#: Names shown for the sections of the pair report (``PairResult.to_json``); other keys are humanized.
REPORT_SECTIONS = {
    "m4": "Comparación A ↔ B (M4)", "A": "Imagen A", "B": "Imagen B",
    "m1": "Preparación de la foto (M1)", "m3": "Partes y daños (M2 · M3)", "segundos": "Tiempos (s)",
}


def report_label(key: str) -> str:
    """How a key of the JSON report is shown: its section name, or the key with spaces."""
    return REPORT_SECTIONS.get(key) or key.replace("_", " ").capitalize()


def report_value(value) -> str:
    """One value of the JSON report as text: Sí/No, rounded numbers, lists inline, ``—`` for empty."""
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
    """A list of records: shown as a table instead of a key-value list."""
    return isinstance(value, list) and any(isinstance(v, dict) for v in value)


def report_fields(data: dict) -> List[Tuple[str, str]]:
    """The plain fields of a report object (no nested objects nor lists of records), as (label, text)."""
    return [(report_label(k), report_value(v)) for k, v in data.items()
            if not isinstance(v, dict) and not is_table(v)]


def report_table(items: list) -> List[dict]:
    """Rows of a list of records; every cell as text so mixed types never break the table."""
    return [{report_label(k): report_value(v) for k, v in item.items()} if isinstance(item, dict)
            else {"Valor": report_value(item)} for item in items]
