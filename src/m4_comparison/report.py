"""Arma y escribe el reporte M4 de un par A/B (módulo M4 de la tesis).

El reporte sigue el modelo de datos de la tesis (``ReporteComparacion`` y
``DanoComparado``, sección 4.9.2): el estado de cada daño más lo que RF09 pide de
cada uno: tipo, parte, ubicación y confianza. Trabaja sobre los reportes JSON de
M3, así se prueba sin modelos.

Un daño de A sin pareja no tiene píxeles en B. ``bbox_en_b`` es donde se
esperaría ahí: a través de la parte emparejada si existe; si no, escalando al
tamaño de B. Es una estimación, usada para dibujar el mapa de cambios.

Un par que no pasa la verificación de vista de :mod:`src.m4_comparison.view_check`
se bloquea: no se clasifica ningún daño y no hay mapa de cambios, salvo que el
agente fuerce la comparación, lo cual se registra y manda todo daño a revisión.

Con histéresis (``apoyo_a`` / ``apoyo_b``, ver :mod:`src.m4_comparison.damages`)
un daño puede ser preexistente por una pareja bajo el umbral de daño. Las
detecciones de soporte usadas como pareja se listan en ``histeresis``, así cada
``id_a`` / ``id_b`` del reporte se puede consultar.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence

import cv2
import numpy as np

from src.m4_comparison.damages import (DEFAULT_DAMAGE_MAX_DISTANCE, NO_VISIBLE, NUEVO, PREEXISTENTE,
                                       DamageStatus, compare_reports)
from src.m4_comparison.parts import DEFAULT_PART_MAX_DISTANCE, PartMatching

REPORT_FILE = "reporte_par.json"
CHANGE_MAP_FILE = "mapa_cambios.png"


def _scale_box(bbox, report_a: dict, report_b: dict) -> List[float]:
    scale_x, scale_y = report_b["width"] / report_a["width"], report_b["height"] / report_a["height"]
    x1, y1, x2, y2 = bbox
    return [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]


def _through_part(bbox, part_a: dict, part_b: dict) -> List[float]:
    """Mueve una caja de una parte de A al mismo lugar relativo de su pareja en B."""
    ax1, ay1, ax2, ay2 = part_a["bbox"]
    bx1, by1, bx2, by2 = part_b["bbox"]
    scale_x = (bx2 - bx1) / max(ax2 - ax1, 1e-6)
    scale_y = (by2 - by1) / max(ay2 - ay1, 1e-6)
    x1, y1, x2, y2 = bbox
    return [bx1 + (x1 - ax1) * scale_x, by1 + (y1 - ay1) * scale_y,
            bx1 + (x2 - ax1) * scale_x, by1 + (y2 - ay1) * scale_y]


def expected_box_in_b(dano_a: dict, report_a: dict, report_b: dict, partes: PartMatching) -> List[float]:
    """Dónde debería aparecer en B un daño de A, recortado a la imagen y redondeado."""
    part_b_id = partes.a_to_b().get(dano_a.get("parte_id"))
    if part_b_id is None:
        box = _scale_box(dano_a["bbox"], report_a, report_b)
    else:
        part_a = next(p for p in report_a["partes"] if p["id"] == dano_a["parte_id"])
        part_b = next(p for p in report_b["partes"] if p["id"] == part_b_id)
        box = _through_part(dano_a["bbox"], part_a, part_b)
    limits = (report_b["width"], report_b["height"]) * 2
    return [round(float(np.clip(value, 0, limit)), 1) for value, limit in zip(box, limits)]


def _compared_damage(status: DamageStatus, by_id_a: Mapping[str, dict], by_id_b: Mapping[str, dict],
                     report_a: dict, report_b: dict, partes: PartMatching, forzada: bool) -> dict:
    # El daño en B describe al par; uno no visible solo existe en A.
    dano = by_id_b[status.id_b] if status.id_b else by_id_a[status.id_a]
    if status.estado == NO_VISIBLE:
        box_in_b = expected_box_in_b(dano, report_a, report_b, partes)
    else:
        box_in_b = dano["bbox"]
    return {
        "estado": status.estado,
        "tipo": status.tipo,
        "parte": status.parte,
        "parte_id": dano["parte_id"],
        "id_a": status.id_a,
        "id_b": status.id_b,
        "confianza": dano["confianza"],
        "bbox": dano["bbox"],
        "bbox_en_b": box_in_b,
        "pos_relativa": dano["pos_relativa"],
        "distancia": status.distancia,
        "metodo": status.metodo,
        "histeresis": status.histeresis,
        "requiere_revision": forzada or status.estado == NO_VISIBLE or status.parte is None,
    }


def build_report(report_a: dict, report_b: dict,
                 part_max_distance: float = DEFAULT_PART_MAX_DISTANCE,
                 damage_max_distance: float = DEFAULT_DAMAGE_MAX_DISTANCE,
                 modelos: Optional[Dict[str, str]] = None, vista: Optional[dict] = None,
                 forzada: bool = False, apoyo_a: Optional[Sequence[dict]] = None,
                 apoyo_b: Optional[Sequence[dict]] = None, umbral_apoyo: Optional[float] = None) -> dict:
    """Compara dos reportes M3 y devuelve el reporte M4 del par.

    Argumentos:
        report_a / report_b: Reportes M3 de las imágenes de antes y después.
        part_max_distance / damage_max_distance: Umbrales de M4, registrados en
            el reporte.
        modelos: Checkpoints que produjeron los reportes M3; ``None`` si se desconocen.
        vista: Verificación de vista como dict; ``None`` si no se corrió.
        forzada: El agente decidió comparar un par que no pasó la verificación.
        apoyo_a / apoyo_b: Detecciones de soporte de cada imagen para la
            histéresis, bajo el umbral de daño; ``None`` = sin histéresis.
        umbral_apoyo: Confianza mínima de las detecciones de soporte, registrada.
    """
    blocked = vista is not None and not vista["comparable"] and not forzada
    apoyo_a, apoyo_b = list(apoyo_a or []), list(apoyo_b or [])
    for danos_m3, apoyo in ((report_a["danos"], apoyo_a), (report_b["danos"], apoyo_b)):
        clash = {d["id"] for d in danos_m3} & {d["id"] for d in apoyo}
        if clash:
            raise ValueError(f"support detections reuse damage ids: {sorted(clash)}")
    danos: List[dict] = []
    used_a, used_b = set(), set()
    if not blocked:
        comparison = compare_reports(report_a, report_b, part_max_distance, damage_max_distance, apoyo_a, apoyo_b)
        by_id_a = {d["id"]: d for d in report_a["danos"] + apoyo_a}
        by_id_b = {d["id"]: d for d in report_b["danos"] + apoyo_b}
        used_a = {s.id_a for s in comparison.danos if s.histeresis}
        used_b = {s.id_b for s in comparison.danos if s.histeresis}
        danos = [_compared_damage(status, by_id_a, by_id_b, report_a, report_b, comparison.partes, forzada)
                 for status in comparison.danos]

    counts = Counter(d["estado"] for d in danos)
    return {
        "imagen_a": report_a.get("archivo"),
        "imagen_b": report_b.get("archivo"),
        "umbral_distancia": damage_max_distance,
        "umbral_distancia_partes": part_max_distance,
        "modelos": modelos,
        "verificacion_vista": vista,
        "comparacion_forzada": forzada,
        "histeresis": None if umbral_apoyo is None else {
            "umbral": umbral_apoyo,
            "a": [d for d in apoyo_a if d["id"] in used_a],
            "b": [d for d in apoyo_b if d["id"] in used_b],
        },
        "resumen": {
            "nuevos": counts[NUEVO],
            "preexistentes": counts[PREEXISTENTE],
            "no_visibles": counts[NO_VISIBLE],
        },
        "danos": danos,
        "mapa_cambios": None if blocked else CHANGE_MAP_FILE,
    }


def save_report(report: dict, change_map: Optional[np.ndarray], output_dir: str) -> Dict[str, Optional[str]]:
    """Escribe el JSON y el mapa de cambios; ``mapa_cambios`` es relativo al JSON.

    Devuelve:
        ``{"json": ..., "change_map": ...}`` con las rutas escritas;
        ``change_map`` es ``None`` en un par bloqueado.
    """
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, REPORT_FILE)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    if report["mapa_cambios"] is None:
        return {"json": json_path, "change_map": None}
    map_path = os.path.join(output_dir, report["mapa_cambios"])
    cv2.imwrite(map_path, change_map)
    return {"json": json_path, "change_map": map_path}
