"""Configuración del detector de partes (módulo de la tesis: Segmentación).

Dataset: ``data/raw/Car parts coco-segmentation/``, una exportación de Roboflow
con 47 categorías de partes. Las imágenes están en cada carpeta de split junto a
su ``_annotations.coco.json``.

El id 0 ("car-parts") es la supercategoría raíz de Roboflow y nunca aparece en
una anotación (verificado en los tres splits), así que se excluye y los 47 ids
reales 1-47 sirven como ids de clase, con 0 para el fondo -> 48 clases.

Dos configs comparten el dataset:

- ``CONFIG``: solo cajas, Faster R-CNN. Con la que se entrenó ``car_parts/v1``;
  se conserva para que esa corrida siga siendo reproducible.
- ``MASK_CONFIG``: segmentación de instancias, Mask R-CNN. Es lo que necesita
  M3: asigna cada daño a la parte que maximiza
  ``area(damage_mask & part_mask) / area(damage_mask)``, que una caja solo
  aproxima. Toda anotación de los tres splits trae polígono (8439 train / 827
  valid / 419 test, sin RLE), así las máscaras se rasterizan exactas.
  ``best_model.pth`` se elige por AP de máscara, pues las máscaras son lo que
  consume M3. Se entrena con ``python -m src.m2_parts.train_masks``. Aplica
  :data:`src.m2_parts.class_map.CLASS_MAP` (izquierda/derecha fusionadas, clases
  raras descartadas) a cada split; ``--no-class-map`` lo desactiva.
"""

from __future__ import annotations

import os
from dataclasses import replace

from src.m2_parts.class_map import CLASS_MAP
from src.m2_parts.class_map_10 import CLASS_MAP_CARPARTS_SEG, CLASS_MAP_ROBOFLOW, FINAL_CLASSES
from src.m2_parts.class_map_hitl import CLASS_MAP_HITL, CLASS_MAP_MIX
from src.detection_common.config import DetectorConfig

CONFIG = DetectorConfig(
    name="car_parts",
    description="car-parts object detector (47 part categories)",
    data_root=os.path.join("data", "raw", "Car parts coco-segmentation"),
    splits={
        "train": ("train", os.path.join("train", "_annotations.coco.json")),
        "valid": ("valid", os.path.join("valid", "_annotations.coco.json")),
        "test": ("test", os.path.join("test", "_annotations.coco.json")),
    },
    train_split="train",
    val_split="valid",
    test_split="test",
    exclude_category_ids=frozenset({0}),
    with_masks=False,
    arch="faster_rcnn",
    default_output=os.path.join("models", "checkpoints", "car_parts", "v1"),
    default_epochs=20,
    default_batch_size=2,
    default_lr=0.005,
)

MASK_CONFIG = replace(
    CONFIG,
    description="car-parts instance segmentation (47 part categories, with masks; M3 input)",
    with_masks=True,
    arch="mask_rcnn",
    default_output=os.path.join("models", "checkpoints", "car_parts", "v2"),
    default_select_by="segm",
    class_map=CLASS_MAP,
)

#: Roboflow en las diez clases de :data:`src.m2_parts.class_map_10.CLASS_MAP_ROBOFLOW`.
#: Para evaluar (``compare_10c --dataset roboflow``); el entrenamiento usa
#: los archivos mixtos (:data:`MASK_10_CONFIG`, :data:`MASK_MIX_CONFIG`).
ROBOFLOW_10_CONFIG = replace(
    MASK_CONFIG,
    description="Roboflow car parts on the 10 final classes (evaluation)",
    default_output="",
    class_map=CLASS_MAP_ROBOFLOW,
    final_classes=FINAL_CLASSES,
)

#: Imágenes de partes de Humans in the Loop (salida de ``hitl_dataset``) en las diez clases.
#: Para evaluar (``compare_10c --dataset hitl``).
HITL_10_CONFIG = replace(
    ROBOFLOW_10_CONFIG,
    description="Humans in the Loop car parts on the 10 final classes (evaluation)",
    data_root=os.path.join("data", "raw"),
    splits={split: (os.path.join("Car parts and car damages dataset", "Car damages dataset", "File1", "img"),
                    os.path.join("hitl_parts_coco", f"instances_{split}.json"))
            for split in ("train", "val", "test")},
    val_split="val",
    exclude_category_ids=frozenset(),
    class_map=CLASS_MAP_HITL,
)

#: Roboflow + HITL fusionados por :mod:`src.m2_parts.mix_dataset` (nombres de archivo
#: relativos a ``data/raw``, categorías ``roboflow/<name>`` y ``hitl/<name>``).
#: Splits: ``train`` (ambos), ``train_roboflow`` (solo Roboflow), ``val`` y
#: ``test`` (ambos).
MIX_10_DATA = replace(
    ROBOFLOW_10_CONFIG,
    description="Roboflow + HITL car parts on the 10 final classes",
    data_root=os.path.join("data", "raw"),
    splits={split: ("", os.path.join("parts_mix_coco", f"instances_{split}.json"))
            for split in ("train", "train_roboflow", "val", "test")},
    val_split="val",
    exclude_category_ids=frozenset(),
    class_map=CLASS_MAP_MIX,
)

#: ``car_parts/v3_10c``: entrenado solo con train de Roboflow; la época se elige con
#: el val de **ambos** datasets (Roboflow 32 + HITL 98), como ``v3_mix``, así las
#: dos corridas difieren solo en las imágenes de entrenamiento. Se entrena con
#: ``python -m src.m2_parts.train_masks_10c``.
MASK_10_CONFIG = replace(
    MIX_10_DATA,
    description="car-parts instance segmentation, 10 classes, Roboflow train (val: Roboflow + HITL)",
    train_split="train_roboflow",
    default_output=os.path.join("models", "checkpoints", "car_parts", "v3_10c"),
)

#: ``car_parts/v3_mix``: train de Roboflow (327) + train de HITL (802) en una etapa,
#: mismo val y receta que ``v3_10c``. Se entrena con ``python -m src.m2_parts.train_masks_mix``.
MASK_MIX_CONFIG = replace(
    MIX_10_DATA,
    description="car-parts instance segmentation, 10 classes, Roboflow + HITL train (val: both)",
    train_split="train",
    default_output=os.path.join("models", "checkpoints", "car_parts", "v3_mix"),
)

#: Carparts-Seg de Ultralytics (salida de ``ndjson_a_coco.py``) con los mismos diez ids,
#: **solo para la prueba externa** de ``compare_10c --dataset carparts_seg``; no se
#: usa para entrenar (decidido el 2026-11-06): su val/test son copias aumentadas
#: de sus fotos de train, y door/glass/faros de niebla siguen otro criterio de
#: etiquetado. No etiqueta fender ni grille, así que ``final_classes`` fuerza
#: los diez ids. Los ids de categoría son el índice del ndjson + 1; no se excluye nada.
CARPARTS_SEG_10_CONFIG = replace(
    ROBOFLOW_10_CONFIG,
    description="Carparts-Seg on the 10 final classes (external test only, not for training)",
    data_root=os.path.join("data", "raw", "carparts_seg"),
    splits={split: (os.path.join("images", split),
                    os.path.join("annotations", f"instances_{split}.json"))
            for split in ("train", "val", "test")},
    val_split="val",
    exclude_category_ids=frozenset(),
    default_output="",
    class_map=CLASS_MAP_CARPARTS_SEG,
)

#: Datos preprocesados con M1 v2 (``scripts/preprocess_training_data.py``), estructura
#: ``data/processed/partes/{train,val,test}/{img,annotations}``. Misma receta y
#: clases que :data:`MASK_MIX_CONFIG`; las imágenes ya vienen preprocesadas, así
#: que se entrena sin ``--preprocess``.
MASK_MIX_M1V2_CONFIG = replace(
    MASK_MIX_CONFIG,
    description="car-parts instance segmentation, 10 classes, Roboflow + HITL train, M1 v2 data",
    data_root=os.path.join("data", "processed", "partes"),
    splits={
        "train": (os.path.join("train", "img"), os.path.join("train", "annotations", "mix_10clases.json")),
        "train_roboflow": (os.path.join("train", "img"),
                           os.path.join("train", "annotations", "mix_10clases_solo_roboflow.json")),
        "val": (os.path.join("val", "img"), os.path.join("val", "annotations", "mix_10clases.json")),
        "test": (os.path.join("test", "img"), os.path.join("test", "annotations", "mix_10clases.json")),
    },
    default_output=os.path.join("models", "checkpoints", "car_parts", "v4_mix_m1v2"),
)
