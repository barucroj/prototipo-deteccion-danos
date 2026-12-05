"""Configuración del detector de daños (módulo de la tesis: Detección de Daños).

Dataset: ``data/raw/CarDD_release/CarDD_release/CarDD_COCO/``, CarDD con 6
categorías de daño (abolladura, rayón, grieta, cristal roto, faro roto, llanta
ponchada) con ids contiguos 1-6, así los ids se usan tal cual con 0 para el
fondo -> 7 clases.

La estructura difiere de car-parts: las imágenes están en carpetas
``{split}2017/`` y los tres JSON de anotaciones comparten ``annotations/``. El
split de validación se llama ``val``, no ``valid``.

Máscaras: cada anotación de CarDD trae un solo polígono (verificado en los tres
splits, sin RLE ni crowds), así las máscaras se rasterizan con cv2 y el detector
es una Mask R-CNN. Importa porque un rayón es largo, delgado y casi siempre
diagonal: su caja es casi todo fondo, así que una caja sola ubica mal el daño y
da una imagen pobre para el reporte.

Las clases están desbalanceadas (instancias de entrenamiento): rayón 2560,
abolladura 1806, grieta 651, faro roto 494, cristal roto 475, llanta ponchada 225.
El AP de ``tire flat`` es la cifra menos fiable.
"""

from __future__ import annotations

import os

from src.detection_common.config import DetectorConfig

_COCO_ROOT = os.path.join(
    "data", "raw", "CarDD_release", "CarDD_release", "CarDD_COCO"
)

CONFIG = DetectorConfig(
    name="damage",
    description="vehicle damage detector (6 CarDD damage types, with masks)",
    data_root=_COCO_ROOT,
    splits={
        "train": ("train2017", os.path.join("annotations", "instances_train2017.json")),
        "val": ("val2017", os.path.join("annotations", "instances_val2017.json")),
        "test": ("test2017", os.path.join("annotations", "instances_test2017.json")),
    },
    train_split="train",
    val_split="val",
    test_split="test",
    exclude_category_ids=frozenset(),
    with_masks=True,
    arch="mask_rcnn",
    # CarDD es ~8x el split de entrenamiento de car-parts (2816 vs 333 imágenes) a ~1000 px,
    # así que menos épocas rinden más y el tamaño de lote lo limita la RTX 3050 de 6 GB.
    # v1 (el modelo de daños actual) vive en damage/v1; usar v2 por defecto evita que
    # un `damage.train` sin argumentos lo sobrescriba. Pasa siempre --output en corridas nuevas.
    default_output=os.path.join("models", "checkpoints", "damage", "v2"),
    default_epochs=12,
    default_batch_size=2,
    default_lr=0.005,
    # M3 cruza *máscaras* de daño con máscaras de partes, así best_model.pth se elige
    # por AP de máscara. damage/v1 se eligió por AP de caja (su mejor época fue la misma).
    default_select_by="segm",
)

#: CarDD preprocesado con M1 v2 (``scripts/preprocess_training_data.py``), estructura
#: ``data/processed/danos/{train,val,test}/{img,annotations}``. Misma receta que
#: :data:`CONFIG`; las imágenes ya vienen preprocesadas, así que se entrena sin ``--preprocess``.
CONFIG_M1V2 = DetectorConfig(
    name="damage",
    description="vehicle damage detector (6 CarDD damage types, with masks), M1 v2 data",
    data_root=os.path.join("data", "processed", "danos"),
    splits={p: (os.path.join(p, "img"), os.path.join(p, "annotations", "cardd.json")) for p in ("train", "val", "test")},
    train_split="train",
    val_split="val",
    test_split="test",
    exclude_category_ids=frozenset(),
    with_masks=True,
    arch="mask_rcnn",
    default_output=os.path.join("models", "checkpoints", "damage", "v3_m1v2"),
    default_epochs=12,
    default_batch_size=2,
    default_lr=0.005,
    default_select_by="segm",
)
