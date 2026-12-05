"""Fusiona detecciones de daño duplicadas: mismo tipo, misma región (módulo M3 de la tesis).

El NMS de Mask R-CNN trabaja con cajas, así un daño puede salir dos veces: dos
máscaras de la misma abolladura casi superpuestas, o la caja de un rayón largo
que contiene otro más corto. En M4 la copia extra se vuelve un daño "nuevo" falso.

Dos detecciones se fusionan si se cumple **todo** esto:

* mismo tipo de daño;
* misma instancia de parte (``part_index``), o ambas sin asignar; partes
  distintas conservan daños distintos, p. ej. dos faros rotos bajo una sola
  detección enorme;
* sus máscaras se traslapan: IoU >= ``min_iou`` **o** la menor queda dentro de
  la otra al menos en ``min_containment`` de su área. El IoU solo no detecta un
  rayón corto dentro de uno largo (IoU 0.25, contención 0.99 en batch1 p01).

La fusión es transitiva (componentes conexas). El daño fusionado tiene la máscara
unión, la caja de esa unión y la mayor confianza del grupo; quien llama recalcula
su parte y ``pos_relativa`` sobre la máscara unión.

Los umbrales salen de tres casos de batch1 (p01, p06, p09): **sin calibrar**.

Solo numpy, sin torch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MERGE_IOU = 0.5
DEFAULT_MERGE_CONTAINMENT = 0.8


@dataclass(frozen=True)
class MergeSettings:
    """Si se fusionan, y cuándo, las detecciones del mismo tipo en la misma región."""

    enabled: bool = True
    min_iou: float = DEFAULT_MERGE_IOU
    min_containment: float = DEFAULT_MERGE_CONTAINMENT

    def to_json(self) -> dict:
        record = asdict(self)
        return {"activa": record["enabled"], "iou_minimo": record["min_iou"],
                "contencion_minima": record["min_containment"]}


NO_MERGE = MergeSettings(enabled=False)


def _boxes_touch(box_a: Sequence[float], box_b: Sequence[float]) -> bool:
    return not (box_a[2] <= box_b[0] or box_b[2] <= box_a[0] or box_a[3] <= box_b[1] or box_b[3] <= box_a[1])


def mask_overlap(mask_a: np.ndarray, mask_b: np.ndarray) -> Tuple[float, float]:
    """``(IoU, contención)`` de dos máscaras booleanas.

    La contención es ``area(a & b) / min(area(a), area(b))``: 1.0 si la máscara
    menor queda toda dentro de la mayor. Ambas son 0 si una máscara está vacía.
    """
    either = mask_a | mask_b
    rows = np.flatnonzero(either.any(axis=1))
    if rows.size == 0:
        return 0.0, 0.0
    cols = np.flatnonzero(either.any(axis=0))
    window = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    a, b = mask_a[window], mask_b[window]
    area_a, area_b = int(a.sum()), int(b.sum())
    if area_a == 0 or area_b == 0:
        return 0.0, 0.0
    inter = int(np.logical_and(a, b).sum())
    return inter / (area_a + area_b - inter), inter / min(area_a, area_b)


def merge_groups(names: Sequence[str], boxes: np.ndarray, masks: np.ndarray,
                 part_indices: Sequence[Optional[int]], settings: MergeSettings) -> List[List[int]]:
    """Agrupa las detecciones que son el mismo daño.

    Argumentos:
        names: Tipo de daño por detección.
        boxes: Cajas xyxy (N, 4), solo para saltar pares que no pueden traslaparse.
        masks: Máscaras booleanas (N, H, W).
        part_indices: Instancia de parte asignada por detección (``None`` = sin parte).
        settings: Umbrales; con ``enabled=False`` cada detección es su propio grupo.

    Devuelve:
        Grupos de índices, cada uno ordenado, en orden de su primer índice (se
        conserva el orden de entrada, por confianza descendente). Cada índice
        aparece exactamente una vez.
    """
    n = len(names)
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if settings.enabled:
        for i in range(n):
            for j in range(i + 1, n):
                if names[i] != names[j] or part_indices[i] != part_indices[j]:
                    continue
                if not _boxes_touch(boxes[i], boxes[j]):
                    continue
                iou, containment = mask_overlap(masks[i], masks[j])
                if iou >= settings.min_iou or containment >= settings.min_containment:
                    parent[max(root(i), root(j))] = min(root(i), root(j))

    groups: dict = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return [sorted(g) for _, g in sorted(groups.items(), key=lambda item: min(item[1]))]


def mask_box(mask: np.ndarray) -> Optional[List[float]]:
    """Caja xyxy de los píxeles True (borde derecho/inferior exclusivo, como torchvision); ``None`` si está vacía."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return [float(cols[0]), float(rows[0]), float(cols[-1] + 1), float(rows[-1] + 1)]


def merge_detections(names: Sequence[str], scores: np.ndarray, boxes: np.ndarray, masks: np.ndarray,
                     groups: Sequence[Sequence[int]]):
    """Reduce cada grupo a una detección.

    Devuelve:
        ``(names, scores, boxes, masks)`` con una entrada por grupo: el tipo del
        grupo, su mayor score, la caja de la máscara unión (la unión de las cajas
        si las máscaras están vacías) y la máscara unión.
    """
    out_names, out_scores, out_boxes, out_masks = [], [], [], []
    for group in groups:
        group = list(group)
        out_names.append(names[group[0]])
        out_scores.append(float(np.max(scores[group])))
        if len(group) == 1:
            out_boxes.append(np.asarray(boxes[group[0]], dtype=float))
            out_masks.append(masks[group[0]])
            continue
        union = np.logical_or.reduce(masks[group], axis=0)
        box = mask_box(union)
        if box is None:
            members = np.asarray(boxes[group], dtype=float)
            box = [members[:, 0].min(), members[:, 1].min(), members[:, 2].max(), members[:, 3].max()]
        out_boxes.append(np.asarray(box, dtype=float))
        out_masks.append(union)

    height, width = masks.shape[1:] if masks.ndim == 3 else (0, 0)
    return (out_names, np.asarray(out_scores, dtype=float), np.asarray(out_boxes, dtype=float).reshape(-1, 4),
            np.asarray(out_masks, dtype=bool).reshape(-1, height, width))


def add_merge_arguments(parser) -> None:
    """``--no-merge``, ``--merge-iou`` y ``--merge-containment`` para los CLI."""
    parser.add_argument("--no-merge", action="store_true",
                        help="do not merge same-type damages in the same region (M3)")
    parser.add_argument("--merge-iou", type=float, default=DEFAULT_MERGE_IOU,
                        help="mask IoU from which two same-type damages are merged")
    parser.add_argument("--merge-containment", type=float, default=DEFAULT_MERGE_CONTAINMENT,
                        help="fraction of the smaller mask inside the other from which they are merged")


def merge_settings_from_args(args) -> MergeSettings:
    return MergeSettings(enabled=not args.no_merge, min_iou=args.merge_iou,
                         min_containment=args.merge_containment)
