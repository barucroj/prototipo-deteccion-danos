"""Métricas de punta a punta del pipeline A/B contra un lote etiquetado.

En cada imagen, los daños etiquetados se emparejan con los que detectó M3 por IoU
de caja (húngaro, con umbral ``min_iou``; el tipo no tiene que coincidir). Cada
daño real toma el estado que M4 dio a su detección:

- ``nuevo`` / ``preexistente`` / ``no_visible``: lo que dijo M4.
- ``emparejado_mal``: un daño preexistente real que M4 llamó preexistente pero
  emparejó con una detección que no es el mismo daño.
- ``sin_clasificar``: detectado, pero el par no pasó la verificación de vista.
- ``no_detectado``: M3 no encontró nada encima.

Una entrada de la comparación sin detecciones que coincidan con un daño real es
una detección *falsa* con el estado que le dio M4. Un ``nuevo`` falso es el error
costoso: se le cobraría al cliente.

Solo se miden los daños nuevos, pues son los que se cobrarían:

- Por daño: precisión, recall y F1 de ``nuevo`` contra todo lo demás. Un falso
  positivo es todo lo marcado ``nuevo`` que no es un daño nuevo real. Una
  detección falsa marcada preexistente o no visible no cuesta y no se cuenta.
- Por par: "¿B tiene un daño nuevo?". La exactitud requiere negativos, así que
  solo tiene sentido con pares sin daños nuevos. Un par es *exacto* si se hallan
  todos sus daños nuevos y nada más se marca nuevo.

Los demás estados se guardan como datos (matriz de confusión), sin métricas.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.evaluation.ground_truth import PairGroundTruth
from src.m4_comparison.damages import NO_VISIBLE, NUEVO, PREEXISTENTE

DEFAULT_MIN_IOU = 0.3

EMPAREJADO_MAL = "emparejado_mal"
SIN_CLASIFICAR = "sin_clasificar"
NO_DETECTADO = "no_detectado"

REAL_STATES = (NUEVO, PREEXISTENTE, NO_VISIBLE)
PREDICTED_STATES = (NUEVO, PREEXISTENTE, NO_VISIBLE, EMPAREJADO_MAL, SIN_CLASIFICAR, NO_DETECTADO)
FALSE_STATES = (NUEVO, PREEXISTENTE, NO_VISIBLE, SIN_CLASIFICAR)


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """IoU de dos cajas ``[x1, y1, x2, y2]``."""
    width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = ((box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
             + (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]) - inter)
    return float(inter / union) if union > 0 else 0.0


def match_boxes(real: Sequence[Sequence[float]], detected: Sequence[Sequence[float]],
                min_iou: float) -> List[Tuple[int, int, float]]:
    """Empareja cajas reales y detectadas maximizando el número de pares y luego su IoU.

    Devuelve:
        ``(index_real, index_detected, iou)`` por par con ``iou >= min_iou``.

    Mismo umbral que :func:`src.m4_comparison.matching.match_points`: un par
    inválido cuesta más que cualquier suma de pares válidos.
    """
    if len(real) == 0 or len(detected) == 0:
        return []
    ious = np.array([[box_iou(r, d) for d in detected] for r in real])
    invalid = ious < min_iou
    cost = 1.0 - ious
    forbidden = 1.0 + cost[~invalid].sum() if (~invalid).any() else 1.0
    rows, cols = linear_sum_assignment(np.where(invalid, forbidden, cost))
    return [(int(r), int(c), float(ious[r, c])) for r, c in zip(rows, cols) if not invalid[r, c]]


def evaluate_pair(truth: PairGroundTruth, report_a: dict, report_b: dict, comparison: dict,
                  min_iou: float = DEFAULT_MIN_IOU) -> dict:
    """Compara los reportes M3 y el reporte M4 de un par con su verdad de referencia.

    Argumentos:
        report_a / report_b: Reportes M3 (``danos`` con ``id``, ``tipo``, ``bbox``).
        comparison: Reporte M4; ``mapa_cambios`` es ``None`` en un par bloqueado.
            Las detecciones de soporte de ``histeresis`` se suman a las de cada
            imagen.

    Las cajas etiquetadas se llevan a los píxeles que vio el detector (M1 pudo
    reducir una foto para igualar el par, ver :func:`scale_boxes`), así
    ``bbox_real_a`` / ``bbox_real_b`` están en píxeles de las imágenes analizadas.

    Devuelve:
        ``{"par", "vista", "comparable", "danos": [...], "falsos": [...]}``, una
        entrada por daño real y por detección falsa.
    """
    blocked = comparison["mapa_cambios"] is None
    # Una detección de soporte que M4 usó como pareja (histéresis) cuenta como detección.
    support = comparison.get("histeresis") or {"a": [], "b": []}
    detected_a, detected_b = report_a["danos"] + support["a"], report_b["danos"] + support["b"]
    real_a = scale_boxes([x.bbox for x in truth.danos_a], truth.size_a, report_a)
    real_b = scale_boxes([x.bbox for x in truth.danos_b], truth.size_b, report_b)
    match_a = {r: (detected_a[d]["id"], iou) for r, d, iou in
               match_boxes(real_a, [x["bbox"] for x in detected_a], min_iou)}
    match_b = {r: (detected_b[d]["id"], iou) for r, d, iou in
               match_boxes(real_b, [x["bbox"] for x in detected_b], min_iou)}
    by_id_a = {e["id_a"]: e for e in comparison["danos"] if e["id_a"]}
    by_id_b = {e["id_b"]: e for e in comparison["danos"] if e["id_b"]}
    tipo_a = {d["id"]: d["tipo"] for d in detected_a}
    tipo_b = {d["id"]: d["tipo"] for d in detected_b}

    danos = []
    for real in truth.physical_damages():
        id_a, iou_a = match_a.get(real.index_a, (None, None)) if real.index_a is not None else (None, None)
        id_b, iou_b = match_b.get(real.index_b, (None, None)) if real.index_b is not None else (None, None)
        if id_b is not None:
            entry, tipo = by_id_b.get(id_b), tipo_b[id_b]
        elif id_a is not None:
            entry, tipo = by_id_a.get(id_a), tipo_a[id_a]
        else:
            entry, tipo = None, None

        if tipo is None:
            estado = NO_DETECTADO
        elif blocked:
            estado = SIN_CLASIFICAR
        else:
            estado = entry["estado"]
            wrong_partner = (entry["id_a"], entry["id_b"]) != (id_a, id_b)
            if real.estado == PREEXISTENTE and estado == PREEXISTENTE and wrong_partner:
                estado = EMPAREJADO_MAL
        danos.append({"id": real.id, "tipo": real.tipo, "estado_real": real.estado, "estado_predicho": estado,
                      "tipo_predicho": tipo, "id_a": id_a, "id_b": id_b,
                      "iou_a": _round(iou_a), "iou_b": _round(iou_b), **_real_boxes(real, real_a, real_b)})

    matched_a = {v[0] for v in match_a.values()}
    matched_b = {v[0] for v in match_b.values()}
    if blocked:
        candidates = ([{"id_a": d["id"], "id_b": None, "tipo": d["tipo"], "confianza": d["confianza"],
                        "estado": SIN_CLASIFICAR} for d in detected_a]
                      + [{"id_a": None, "id_b": d["id"], "tipo": d["tipo"], "confianza": d["confianza"],
                          "estado": SIN_CLASIFICAR} for d in detected_b])
    else:
        candidates = comparison["danos"]
    falsos = [{"id_a": e["id_a"], "id_b": e["id_b"], "tipo": e["tipo"], "confianza": e["confianza"],
               "estado_predicho": e["estado"]}
              for e in candidates if e["id_a"] not in matched_a and e["id_b"] not in matched_b]

    return {"par": truth.par, "vista": truth.vista, "comparable": not blocked, "danos": danos, "falsos": falsos}


def failed_pair(truth: PairGroundTruth, error: str) -> dict:
    """Un par que el pipeline no pudo correr (M1 rechazó una foto): sus daños quedan sin clasificar.

    No se analizó nada, así que las cajas siguen en píxeles de las imágenes etiquetadas.
    """
    real_a = [list(map(float, x.bbox)) for x in truth.danos_a]
    real_b = [list(map(float, x.bbox)) for x in truth.danos_b]
    danos = [{"id": real.id, "tipo": real.tipo, "estado_real": real.estado, "estado_predicho": SIN_CLASIFICAR,
              "tipo_predicho": None, "id_a": None, "id_b": None, "iou_a": None, "iou_b": None,
              **_real_boxes(real, real_a, real_b)}
             for real in truth.physical_damages()]
    return {"par": truth.par, "vista": truth.vista, "comparable": False, "error": error,
            "danos": danos, "falsos": []}


def scale_boxes(boxes: Sequence[Sequence[float]], labeled_size: Optional[Tuple[int, int]],
                report: dict) -> List[List[float]]:
    """Cajas etiquetadas ``[x1, y1, x2, y2]`` reescaladas de la imagen etiquetada a la analizada.

    ``labeled_size`` es el (ancho, alto) de la imagen etiquetada y ``width`` /
    ``height`` del reporte el tamaño con que trabajó M3. Si falta alguno o son
    iguales, las cajas se devuelven sin cambio.
    """
    boxes = [list(map(float, box)) for box in boxes]
    if labeled_size is None or "width" not in report or "height" not in report:
        return boxes
    sx, sy = report["width"] / labeled_size[0], report["height"] / labeled_size[1]
    if sx == 1 and sy == 1:
        return boxes
    return [[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in boxes]


def _real_boxes(real, real_a: List[List[float]], real_b: List[List[float]]) -> dict:
    """Cajas etiquetadas de un daño real en A y B; ``None`` donde no es visible."""
    return {"bbox_real_a": None if real.index_a is None else [round(v, 1) for v in real_a[real.index_a]],
            "bbox_real_b": None if real.index_b is None else [round(v, 1) for v in real_b[real.index_b]]}


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 3)


def _ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def _f1(precision: Optional[float], recall: Optional[float]) -> Optional[float]:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return round(2 * precision * recall / (precision + recall), 4)


def pair_outcome(pair: dict) -> dict:
    """Daños nuevos de un par: si hay uno, si se marcó uno y si el par es exacto."""
    real_new = [d for d in pair["danos"] if d["estado_real"] == NUEVO]
    found = sum(d["estado_predicho"] == NUEVO for d in real_new)
    wrong = (sum(d["estado_real"] != NUEVO and d["estado_predicho"] == NUEVO for d in pair["danos"])
             + sum(f["estado_predicho"] == NUEVO for f in pair["falsos"]))
    return {"tiene_nuevo": bool(real_new), "marca_nuevo": found + wrong > 0,
            "exacto": found == len(real_new) and wrong == 0}


def summarize(pairs: List[dict]) -> dict:
    """Agrega los resultados de :func:`evaluate_pair` en las métricas del lote.

    Devuelve:
        ``nuevo`` (por daño: P, R, F1, VP, FP separados en detecciones falsas y
        daños reales no nuevos, FN), ``por_par`` (confusión por par, exactitud y
        pares exactos) y como datos ``matriz`` (estado real -> estado predicho),
        ``falsos`` (detecciones falsas por estado predicho), ``deteccion`` y
        ``tipos``. Una métrica con denominador cero es ``None``.
    """
    matrix = {real: {pred: 0 for pred in PREDICTED_STATES} for real in REAL_STATES}
    falsos = Counter({state: 0 for state in FALSE_STATES})
    tipos = Counter()
    for pair in pairs:
        for dano in pair["danos"]:
            matrix[dano["estado_real"]][dano["estado_predicho"]] += 1
            if dano["tipo_predicho"] is not None:
                tipos[(dano["tipo"], dano["tipo_predicho"])] += 1
        for falso in pair["falsos"]:
            falsos[falso["estado_predicho"]] += 1

    tp = matrix[NUEVO][NUEVO]
    support = sum(matrix[NUEVO].values())
    fp_reales = sum(matrix[state][NUEVO] for state in REAL_STATES if state != NUEVO)
    fp = falsos[NUEVO] + fp_reales
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, support)
    nuevo = {"precision": precision, "recall": recall, "f1": _f1(precision, recall), "soporte": support,
             "tp": tp, "fp": fp, "fn": support - tp, "fp_falsos": falsos[NUEVO], "fp_reales": fp_reales,
             "falsos_por_par": _ratio(fp, len(pairs))}

    outcomes = [pair_outcome(pair) for pair in pairs]
    pair_tp = sum(o["tiene_nuevo"] and o["marca_nuevo"] for o in outcomes)
    pair_fp = sum(not o["tiene_nuevo"] and o["marca_nuevo"] for o in outcomes)
    pair_fn = sum(o["tiene_nuevo"] and not o["marca_nuevo"] for o in outcomes)
    pair_tn = len(outcomes) - pair_tp - pair_fp - pair_fn
    exactos = sum(o["exacto"] for o in outcomes)
    por_par = {"positivos": pair_tp + pair_fn, "negativos": pair_fp + pair_tn,
               "tp": pair_tp, "fp": pair_fp, "fn": pair_fn, "tn": pair_tn,
               "accuracy": _ratio(pair_tp + pair_tn, len(outcomes)),
               "exactos": exactos, "exactos_ratio": _ratio(exactos, len(outcomes))}

    reales = sum(sum(row.values()) for row in matrix.values())
    total_falsos = sum(falsos.values())
    detectados = reales - sum(matrix[state][NO_DETECTADO] for state in REAL_STATES)
    tipo_ok = sum(n for (real, pred), n in tipos.items() if real == pred)
    return {
        "pares": len(pairs),
        "pares_bloqueados": sum(not pair["comparable"] for pair in pairs),
        "nuevo": nuevo,
        "por_par": por_par,
        "matriz": matrix,
        "falsos": dict(falsos),
        "deteccion": {"reales": reales, "detectados": detectados, "recall": _ratio(detectados, reales),
                      "falsos": total_falsos, "falsos_por_par": _ratio(total_falsos, len(pairs))},
        "tipos": {"detectados": sum(tipos.values()), "coinciden": tipo_ok,
                  "accuracy": _ratio(tipo_ok, sum(tipos.values())),
                  "confusion": [{"real": real, "predicho": pred, "n": n}
                                for (real, pred), n in sorted(tipos.items())]},
    }
