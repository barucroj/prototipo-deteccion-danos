"""Configuración por dataset de un detector.

Todo lo que distingue a los dos detectores vive en un ``DetectorConfig``; el
ciclo de entrenamiento, el dataset, el modelo y la evaluación son genéricos y se
guían por él. Un tercer detector solo requiere otra config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Optional, Tuple


@dataclass(frozen=True)
class DetectorConfig:
    """Describe un dataset de detección estilo COCO y cómo entrenar con él.

    Argumentos:
        name: Nombre corto para los logs y la subcarpeta de checkpoints por
            defecto (p. ej. ``"car_parts"``, ``"damage"``).
        description: Descripción de una línea, impresa al iniciar.
        data_root: Raíz del dataset, relativa al proyecto.
        splits: Nombre lógico de split -> ``(images_subdir, annotations_relpath)``,
            ambos relativos a ``data_root``. car-parts guarda el JSON dentro de
            cada split; CarDD guarda los tres en ``annotations/``.
        train_split / val_split / test_split: Claves de ``splits`` a usar.
        exclude_category_ids: Ids en ``categories`` que no son clases reales
            (Roboflow exporta una supercategoría con id 0).
        with_masks: Si es True el dataset entrega máscaras y ``arch`` debe ser
            una variante de Mask R-CNN.
        arch: Clave de :func:`src.detection_common.model.build_model`.
        default_output: Carpeta ``--output`` de checkpoints por defecto.
        default_epochs / default_batch_size / default_lr: Valores por defecto
            del CLI, ajustados por dataset (CarDD es ~8x mayor que car-parts).
        class_map: Tabla opcional nombre original -> nombre final (o ``None`` =
            descartar) aplicada a cada split; ver
            :func:`src.detection_common.coco_dataset.apply_class_map`.
        final_classes: Conjunto fijo opcional de clases finales para
            ``class_map``; fija los ids aunque el dataset no etiquete alguna
            (ver :func:`src.detection_common.coco_dataset.final_categories`).
        default_select_by: AP COCO que elige ``best_model.pth``: ``"bbox"`` o
            ``"segm"`` (AP de máscara; solo con ``with_masks``). Usa ``"segm"``
            si un módulo posterior consume las máscaras.
    """

    name: str
    description: str
    data_root: str
    splits: Dict[str, Tuple[str, str]]
    train_split: str = "train"
    val_split: str = "valid"
    test_split: str = "test"
    exclude_category_ids: FrozenSet[int] = field(default_factory=frozenset)
    with_masks: bool = False
    arch: str = "faster_rcnn"
    default_output: str = ""
    default_epochs: int = 10
    default_batch_size: int = 2
    default_lr: float = 0.005
    default_select_by: str = "bbox"
    class_map: Optional[Dict[str, Optional[str]]] = None
    final_classes: Optional[Tuple[str, ...]] = None

    def split_paths(self, split: str, data_root: str = None) -> Tuple[str, str]:
        """``(images_dir, annotations_path)`` de un split.

        Argumentos:
            split: Clave de ``self.splits``.
            data_root: Reemplaza ``self.data_root`` (de ``--data-root``).
        """
        if split not in self.splits:
            raise KeyError(
                f"{self.name}: unknown split {split!r}; known splits: {sorted(self.splits)}"
            )
        root = data_root if data_root is not None else self.data_root
        images_subdir, ann_relpath = self.splits[split]
        return os.path.join(root, images_subdir), os.path.join(root, ann_relpath)
