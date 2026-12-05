"""Asigna cada daño detectado a la parte del auto donde está (módulo M3 de la tesis).

El detector de daños corre sobre la imagen completa: sabe *qué* es un daño pero
no *en qué parte del auto* está. Este módulo lo resuelve cruzando cada máscara de
daño con las máscaras de instancias de partes de M2:

* un daño pertenece a la instancia de parte que contiene la mayor fracción de su
  área, ``area(damage & part) / area(damage)``;
* si ninguna parte alcanza ``min_overlap``, el daño queda sin asignar: se
  **conserva**, nunca se descarta, así una parte no detectada no oculta un daño;
* ``rel_pos`` es el centroide del daño normalizado a la caja de su parte, lo que
  M4 compara entre las imágenes de antes y después.

Los pares izquierda/derecha se fusionan en una clase (``front_door``), así el
nombre de clase no identifica una parte. Todo aquí trabaja con *instancias*,
según su índice en la lista que produjo M2.

Solo numpy a propósito: sin torch ni archivos, para probarlo con máscaras sintéticas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_MIN_OVERLAP = 0.5


@dataclass(frozen=True)
class Assignment:
    """Dónde está un daño.

    Argumentos:
        part_index: Índice de la instancia de parte asignada, o ``None`` si
            ninguna parte alcanzó el umbral de traslape.
        overlap: Fracción del área del daño dentro de la mejor parte, en [0, 1].
            Se reporta aunque el daño quede sin asignar.
        rel_pos: ``(x, y)`` del centroide del daño dentro de la caja de su parte,
            cada uno en [0, 1]. ``None`` si no se asignó.
    """

    part_index: Optional[int]
    overlap: float
    rel_pos: Optional[Tuple[float, float]]


def _crop_window(mask: np.ndarray) -> Optional[Tuple[slice, slice]]:
    """Rebanadas de fila/columna que encierran los píxeles True, o ``None`` si está vacía."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def overlap_fractions(damage_mask: np.ndarray, part_masks: Sequence[np.ndarray]) -> np.ndarray:
    """``area(damage & part) / area(damage)`` para cada parte.

    Argumentos:
        damage_mask: Máscara booleana (H, W) de un daño.
        part_masks: Máscaras booleanas (H, W), una por instancia de parte.

    Devuelve:
        Arreglo float de largo ``len(part_masks)``. Todo ceros si la máscara del
        daño está vacía.
    """
    fractions = np.zeros(len(part_masks), dtype=np.float64)
    window = _crop_window(damage_mask)
    if window is None:
        return fractions

    # Solo la ventana envolvente del daño puede cruzarse con algo; a 12 MP esto
    # evita un AND de imagen completa por parte.
    damage_crop = damage_mask[window]
    area = int(damage_crop.sum())
    for i, part_mask in enumerate(part_masks):
        fractions[i] = np.logical_and(damage_crop, part_mask[window]).sum() / area
    return fractions


def relative_position(damage_mask: np.ndarray, part_box: Sequence[float]) -> Optional[Tuple[float, float]]:
    """Centroide del daño normalizado a la caja de una parte.

    Argumentos:
        damage_mask: Máscara booleana (H, W) de un daño.
        part_box: ``[x1, y1, x2, y2]`` de la parte, en píxeles.

    Devuelve:
        ``(x, y)`` en [0, 1], recortado: un daño que se sale de la caja recibe
        una posición en su borde. ``None`` si la máscara está vacía o la caja no
        tiene área.
    """
    x1, y1, x2, y2 = (float(v) for v in part_box)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return None

    ys, xs = np.nonzero(damage_mask)
    if ys.size == 0:
        return None

    rel_x = (xs.mean() - x1) / width
    rel_y = (ys.mean() - y1) / height
    return float(np.clip(rel_x, 0.0, 1.0)), float(np.clip(rel_y, 0.0, 1.0))


def assign_damage(damage_mask: np.ndarray, part_masks: Sequence[np.ndarray],
                  part_boxes: Sequence[Sequence[float]],
                  min_overlap: float = DEFAULT_MIN_OVERLAP) -> Assignment:
    """Asigna un daño a la instancia de parte con mayor traslape.

    Argumentos:
        damage_mask: Máscara booleana (H, W) del daño.
        part_masks: Máscaras booleanas (H, W), una por instancia de parte.
        part_boxes: ``[x1, y1, x2, y2]`` por parte, en el orden de ``part_masks``.
        min_overlap: Fracción mínima de traslape para aceptar la asignación.

    Los empates van al índice menor. M2 lista las partes por confianza
    descendente, así que es la parte más confiable.
    """
    if len(part_masks) != len(part_boxes):
        raise ValueError(
            f"part_masks ({len(part_masks)}) and part_boxes ({len(part_boxes)}) differ in length")

    fractions = overlap_fractions(damage_mask, part_masks)
    if fractions.size == 0:
        return Assignment(part_index=None, overlap=0.0, rel_pos=None)

    best = int(np.argmax(fractions))
    overlap = float(fractions[best])
    if overlap < min_overlap:
        return Assignment(part_index=None, overlap=overlap, rel_pos=None)

    rel_pos = relative_position(damage_mask, part_boxes[best])
    return Assignment(part_index=best, overlap=overlap, rel_pos=rel_pos)


def assign_damages(damage_masks: Sequence[np.ndarray], part_masks: Sequence[np.ndarray],
                   part_boxes: Sequence[Sequence[float]],
                   min_overlap: float = DEFAULT_MIN_OVERLAP) -> List[Assignment]:
    """:func:`assign_damage` para cada daño, en orden. Nunca descarta uno."""
    return [assign_damage(mask, part_masks, part_boxes, min_overlap) for mask in damage_masks]
