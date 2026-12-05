"""Corre M2 y M3 sobre una imagen y arma el reporte M3 (módulo M3 de la tesis).

Une los dos detectores con :mod:`src.m3_damage.assignment.assign`:

1. la Mask R-CNN de partes da las instancias de partes de la imagen;
2. la Mask R-CNN de daños da los daños, sobre la **imagen completa** (sin recortes);
3. cada daño se asigna a una instancia de parte y recibe su ``pos_relativa``;
4. las detecciones del mismo tipo de un daño en la misma parte se fusionan
   (:mod:`src.m3_damage.assignment.merge`) y se reasignan.

Ambos modelos llegan ya cargados, así quien llama (el orquestador, la demo
manual) carga cada uno una vez y lo reutiliza para A y B.

:func:`build_report` no usa torch y recibe arreglos simples, así el formato del
reporte se prueba con detecciones sintéticas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.m3_damage.assignment.assign import DEFAULT_MIN_OVERLAP, Assignment, assign_damage, assign_damages
from src.m3_damage.assignment.merge import NO_MERGE, MergeSettings, merge_detections, merge_groups

#: Confianza mínima para que una instancia de parte entre en la asignación.
DEFAULT_PART_THRESHOLD = 0.7
#: Confianza mínima para reportar un daño. 0.75 se eligió con batch1 y se confirmó con los
#: pares de prueba de batch3 (2026-11-09); las evaluaciones de los detectores usan sus propios umbrales.
DEFAULT_DAMAGE_THRESHOLD = 0.75


@dataclass
class Detections:
    """Salida de un detector sobre una imagen, filtrada por confianza.

    Argumentos:
        names: Nombre de clase por instancia.
        scores: Confianzas (N,), descendentes (el orden de torchvision).
        boxes: Cajas xyxy (N, 4) en píxeles.
        masks: Máscaras de instancia booleanas (N, H, W).
    """

    names: List[str]
    scores: np.ndarray
    boxes: np.ndarray
    masks: np.ndarray

    def __len__(self) -> int:
        return len(self.names)


@dataclass
class ImageAnalysis:
    """Todo lo que M3 sabe de una imagen.

    ``report`` es el resultado serializable a JSON; las máscaras quedan a su lado
    para dibujar y escribir un PNG por daño.

    ``damages`` y ``assignments`` son posteriores a la fusión, alineados con
    ``report["danos"]``. ``raw_damages`` / ``raw_assignments`` guardan la salida
    del detector antes de fusionar (``None`` = igual a las fusionadas), para poder
    aplicar un umbral mayor y fusionar de nuevo (:func:`restrict_damages`,
    :func:`split_support`).
    """

    report: dict
    parts: Detections
    damages: Detections
    assignments: List[Assignment]
    raw_damages: Optional[Detections] = None
    raw_assignments: Optional[List[Assignment]] = None
    merge: MergeSettings = NO_MERGE


def detect(model, categories: Dict[int, str], image_bgr: np.ndarray, device,
           score_threshold: float) -> Detections:
    """Corre una Mask R-CNN sobre una imagen BGR y conserva las instancias sobre el umbral."""
    import cv2
    import torch
    from torchvision.transforms import functional as F

    tensor = F.to_tensor(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).to(device)
    with torch.no_grad():
        output = model([tensor])[0]

    keep = output["scores"] >= score_threshold
    labels = output["labels"][keep].cpu().numpy()
    # Binarizar en el dispositivo: las máscaras float a 12 MP ocupan 48 MB por instancia en
    # la CPU; las booleanas, 12 MB.
    masks = (output["masks"][keep, 0] >= 0.5).cpu().numpy()
    return Detections(
        names=[categories.get(int(label), str(int(label))) for label in labels],
        scores=output["scores"][keep].cpu().numpy(),
        boxes=output["boxes"][keep].cpu().numpy(),
        masks=masks,
    )


def _round_box(box: Sequence[float]) -> List[float]:
    return [round(float(v), 1) for v in box]


def build_report(parts: Detections, damages: Detections, assignments: Sequence[Assignment],
                 image_label: str, width: int, height: int,
                 file_name: Optional[str] = None,
                 part_threshold: float = DEFAULT_PART_THRESHOLD,
                 damage_threshold: float = DEFAULT_DAMAGE_THRESHOLD,
                 min_overlap: float = DEFAULT_MIN_OVERLAP,
                 damage_ids: Optional[Sequence[str]] = None,
                 merged_from: Optional[Sequence[Optional[List[str]]]] = None,
                 merge: Optional[MergeSettings] = None) -> dict:
    """Arma el JSON de M3 para una imagen.

    Argumentos:
        parts / damages: Detecciones de cada modelo en la imagen.
        assignments: Un :class:`Assignment` por daño, en el mismo orden.
        image_label: Qué imagen del par es (``"A"`` o ``"B"``); antecede a los ids
            de daño para que M4 pueda mezclar los daños de ambas imágenes.
        width / height: Tamaño de la imagen en píxeles.
        file_name: Nombre del archivo de origen, para trazabilidad.
        damage_ids: Id por daño; por defecto ``<label>-01``, ``<label>-02``...
        merged_from: Por daño, los ids de las detecciones fusionadas en él
            (``fusionados``); ``None`` para un daño no fusionado.
        merge: Ajustes de fusión, registrados como ``fusion`` (``None`` = no se registran).

    Un daño sin parte deja ``parte``, ``parte_id`` y ``pos_relativa`` en ``None``;
    ``solapamiento`` sigue reportando su mejor traslape. ``parte_id`` identifica la
    *instancia* de parte: los pares izquierda/derecha comparten nombre de clase,
    así ``parte`` sola no dice qué puerta es.
    """
    if len(assignments) != len(damages):
        raise ValueError(f"{len(damages)} damages but {len(assignments)} assignments")

    part_ids = [f"p-{i + 1:02d}" for i in range(len(parts))]
    partes = [
        {
            "id": part_ids[i],
            "clase_parte": parts.names[i],
            "confianza": round(float(parts.scores[i]), 4),
            "bbox": _round_box(parts.boxes[i]),
            "area_px": int(parts.masks[i].sum()),
        }
        for i in range(len(parts))
    ]

    if damage_ids is None:
        damage_ids = [f"{image_label}-{i + 1:02d}" for i in range(len(damages))]
    danos = []
    for i, assignment in enumerate(assignments):
        assigned = assignment.part_index is not None
        danos.append({
            "id": damage_ids[i],
            "tipo": damages.names[i],
            "confianza": round(float(damages.scores[i]), 4),
            "bbox": _round_box(damages.boxes[i]),
            "area_px": int(damages.masks[i].sum()),
            "parte": parts.names[assignment.part_index] if assigned else None,
            "parte_id": part_ids[assignment.part_index] if assigned else None,
            "solapamiento": round(assignment.overlap, 4),
            "pos_relativa": [round(v, 4) for v in assignment.rel_pos] if assignment.rel_pos else None,
            "fusionados": list(merged_from[i]) if merged_from is not None and merged_from[i] else None,
        })

    return {
        "imagen": image_label,
        "archivo": file_name,
        "width": int(width),
        "height": int(height),
        "umbral_partes": part_threshold,
        "umbral_danos": damage_threshold,
        "umbral_solapamiento": min_overlap,
        "fusion": merge.to_json() if merge is not None else None,
        "partes": partes,
        "danos": danos,
    }


def finish_analysis(parts: Detections, damages: Detections, assignments: Sequence[Assignment],
                    image_label: str, width: int, height: int, file_name: Optional[str] = None,
                    part_threshold: float = DEFAULT_PART_THRESHOLD,
                    damage_threshold: float = DEFAULT_DAMAGE_THRESHOLD,
                    min_overlap: float = DEFAULT_MIN_OVERLAP,
                    merge: MergeSettings = MergeSettings()) -> ImageAnalysis:
    """Fusiona daños duplicados, reasigna los fusionados y arma el reporte.

    ``damages`` / ``assignments`` son la salida del detector ya asignada a partes.
    Los ids se dan antes de fusionar (``B-01``, ``B-02``... por confianza
    descendente); un daño fusionado conserva el id de su miembro más confiable y
    lista todos en ``fusionados``, así los ids pueden tener huecos.
    """
    assignments = list(assignments)
    raw_ids = [f"{image_label}-{i + 1:02d}" for i in range(len(damages))]
    groups = merge_groups(damages.names, damages.boxes, damages.masks,
                          [a.part_index for a in assignments], merge)
    if all(len(g) == 1 for g in groups):
        merged = damages  # nada que fusionar: sin copiar las máscaras (12 MB cada una a 12 MP)
    else:
        names, scores, boxes, masks = merge_detections(damages.names, damages.scores, damages.boxes,
                                                       damages.masks, groups)
        merged = Detections(names=names, scores=scores, boxes=boxes, masks=masks)
    masks = merged.masks
    merged_assignments = [
        assignments[g[0]] if len(g) == 1 else assign_damage(masks[k], parts.masks, parts.boxes, min_overlap)
        for k, g in enumerate(groups)
    ]
    report = build_report(parts, merged, merged_assignments, image_label, width, height, file_name=file_name,
                          part_threshold=part_threshold, damage_threshold=damage_threshold,
                          min_overlap=min_overlap, damage_ids=[raw_ids[g[0]] for g in groups],
                          merged_from=[[raw_ids[i] for i in g] if len(g) > 1 else None for g in groups],
                          merge=merge)
    return ImageAnalysis(report=report, parts=parts, damages=merged, assignments=merged_assignments,
                         raw_damages=damages, raw_assignments=assignments, merge=merge)


def analyze_image(image_bgr: np.ndarray, parts_model, part_categories: Dict[int, str],
                  damage_model, damage_categories: Dict[int, str], device,
                  image_label: str = "A", file_name: Optional[str] = None,
                  part_threshold: float = DEFAULT_PART_THRESHOLD,
                  damage_threshold: float = DEFAULT_DAMAGE_THRESHOLD,
                  min_overlap: float = DEFAULT_MIN_OVERLAP,
                  merge: MergeSettings = MergeSettings()) -> ImageAnalysis:
    """Detecta partes y daños en una imagen, asigna cada daño a una parte y fusiona duplicados."""
    height, width = image_bgr.shape[:2]
    parts = detect(parts_model, part_categories, image_bgr, device, part_threshold)
    damages = detect(damage_model, damage_categories, image_bgr, device, damage_threshold)
    assignments = assign_damages(damages.masks, parts.masks, parts.boxes, min_overlap)
    return finish_analysis(parts, damages, assignments, image_label, width, height, file_name=file_name,
                           part_threshold=part_threshold, damage_threshold=damage_threshold,
                           min_overlap=min_overlap, merge=merge)


def restrict_damages(analysis: ImageAnalysis, threshold: float) -> ImageAnalysis:
    """El resultado de M3 como si el detector de daños hubiera corrido a ``threshold`` (>= el original).

    Filtra las detecciones **antes** de fusionar y fusiona de nuevo con los
    mismos ajustes: un duplicado de baja confianza que el umbral quita no debe
    seguir agrandando el daño fusionado. El detector las da por confianza
    descendente, así una detección conserva su id en cada umbral.
    """
    raw = analysis.raw_damages if analysis.raw_damages is not None else analysis.damages
    raw_assignments = analysis.raw_assignments if analysis.raw_assignments is not None else analysis.assignments
    keep = np.flatnonzero(raw.scores >= threshold)
    damages = Detections(names=[raw.names[i] for i in keep], scores=raw.scores[keep],
                         boxes=raw.boxes[keep], masks=raw.masks[keep])
    assignments = [raw_assignments[i] for i in keep]
    old = analysis.report
    return finish_analysis(analysis.parts, damages, assignments, old["imagen"], old["width"], old["height"],
                           file_name=old["archivo"], part_threshold=old["umbral_partes"],
                           damage_threshold=threshold, min_overlap=old["umbral_solapamiento"],
                           merge=analysis.merge)


def split_support(analysis: ImageAnalysis, threshold: float) -> Tuple[ImageAnalysis, ImageAnalysis]:
    """Separa un análisis de umbral bajo en los daños y el soporte de histéresis.

    Argumentos:
        analysis: M3 corrido con el umbral bajo (de soporte).
        threshold: El umbral de daño.

    Devuelve:
        ``(main, support)``: ``main`` es el análisis a ``threshold``; ``support``
        conserva del análisis de umbral bajo solo los daños fusionados con
        confianza menor a ``threshold`` (un grupo con algún miembro por encima ya
        es un daño de ``main``). Sus ids nunca chocan con los de ``main``.
    """
    main = restrict_damages(analysis, threshold)
    keep = [i for i, score in enumerate(analysis.damages.scores) if score < threshold]
    damages = analysis.damages
    support_damages = Detections(names=[damages.names[i] for i in keep], scores=damages.scores[keep],
                                 boxes=damages.boxes[keep], masks=damages.masks[keep])
    report = dict(analysis.report, danos=[analysis.report["danos"][i] for i in keep])
    support = ImageAnalysis(report=report, parts=analysis.parts, damages=support_damages,
                            assignments=[analysis.assignments[i] for i in keep], merge=analysis.merge)
    return main, support
