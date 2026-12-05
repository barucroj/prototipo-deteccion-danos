"""Dataset de detección estilo COCO, independiente del dataset concreto.

Envuelve cualquier JSON ``instances`` de COCO como ``torch.utils.data.Dataset``
que entrega ``(image_tensor, target_dict)`` en el formato de
``torchvision.models.detection``. Lo usan ambos detectores (ver
:mod:`src.m2_parts.config` y :mod:`src.m3_damage.detector.config`).

Los ids de categoría se usan **tal cual** como ids de clase, con 0 reservado al
fondo, así que ``num_classes = max(id) + 1``. Funciona porque ambos datasets
tienen ids contiguos desde 1 (car-parts 1-47 sin la categoría raíz 0; CarDD 1-6).

Un ``class_map`` opcional (nombre original -> nombre final, o ``None`` para
descartar) reescribe las categorías al cargar: ver :func:`apply_class_map`. Los
ids finales son los nombres finales en orden alfabético -> 1..N, contiguos.

Las máscaras se rasterizan de los polígonos con ``cv2.fillPoly``, sin depender
de ``pycocotools``. Las segmentaciones RLE no se admiten y lanzan error.
"""

from __future__ import annotations

import json
import os
import copy
from collections import Counter, defaultdict
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

try:  # cv2 solo hace falta con with_masks=True
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def polygons_to_mask(segmentation, height: int, width: int) -> np.ndarray:
    """Rasteriza la segmentación poligonal de una anotación a una máscara uint8 {0,1}.

    Argumentos:
        segmentation: Campo ``segmentation`` de COCO: lista de polígonos, cada
            uno una lista plana ``[x0, y0, x1, y1, ...]``.
        height, width: Tamaño de la imagen de los polígonos.

    Lanza:
        TypeError: Si recibe una segmentación RLE (un dict), que requiere
            ``pycocotools``.
    """
    if isinstance(segmentation, dict):
        raise TypeError(
            "RLE segmentation is not supported without pycocotools; "
            "this dataset was expected to use polygon segmentations."
        )
    if cv2 is None:  # pragma: no cover
        raise ImportError("opencv-python is required for with_masks=True")

    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in segmentation:
        if len(polygon) < 6:  # menos de 3 puntos -> sin área
            continue
        points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask


def final_categories(class_map: Mapping[str, Optional[str]],
                     final_classes: Optional[Iterable[str]] = None) -> Dict[int, str]:
    """``{final_id: final_name}``: los nombres finales, ordenados, con ids 1..N.

    Argumentos:
        final_classes: Fija el conjunto de clases finales. Sin él, las clases son
            los destinos no None de ``class_map``; con él son exactamente estos
            nombres, así un dataset sin ejemplos de alguna (Carparts-Seg no
            etiqueta salpicadera ni parrilla) recibe los mismos ids. Cada destino
            no None debe estar entre ellos.
    """
    targets = {name for name in class_map.values() if name is not None}
    if final_classes is None:
        names = sorted(targets)
    else:
        names = sorted(set(final_classes))
        unknown = sorted(targets - set(names))
        if unknown:
            raise ValueError(f"class_map targets {unknown} are not in final_classes {names}")
    return {i: name for i, name in enumerate(names, start=1)}


def apply_class_map(coco: dict, class_map: Mapping[str, Optional[str]],
                    exclude_category_ids: Iterable[int] = (),
                    final_classes: Optional[Iterable[str]] = None) -> Tuple[dict, dict]:
    """Reescribe las categorías de un dict COCO con ``class_map``.

    Primero se quitan las categorías de ``exclude_category_ids``. Cada categoría
    restante debe ser clave de ``class_map`` y cada clave una categoría del
    archivo, así un error de dedo falla en vez de perder o conservar una clase.
    Se quitan las anotaciones de clases mapeadas a ``None``; las clases fusionadas
    comparten id. ``final_classes`` fija los ids finales (ver :func:`final_categories`).

    Devuelve:
        ``(new_coco, stats)``. ``new_coco`` es una copia con ``categories`` finales
        y ``annotations`` remapeadas (imágenes iguales), útil como verdad de
        referencia en COCOeval. ``stats`` cuenta lo que cambió el mapa:
        ``instances_discarded`` por clase original, ``instances_per_final_class``,
        ``images_emptied`` (con anotaciones antes, sin ellas después) e
        ``images_without_annotations`` (ya vacías en el origen).
    """
    excluded = set(exclude_category_ids)
    original = {c["id"]: c["name"] for c in coco["categories"] if c["id"] not in excluded}
    missing = sorted(set(original.values()) - set(class_map))
    unknown = sorted(set(class_map) - set(original.values()))
    if missing or unknown:
        raise ValueError(f"class_map does not match the dataset: missing {missing}, "
                         f"unknown {unknown}")

    final = final_categories(class_map, final_classes)
    final_id = {name: i for i, name in final.items()}
    id_map = {cid: (final_id[class_map[name]] if class_map[name] is not None else None)
              for cid, name in original.items()}

    kept, discarded, per_final = [], Counter(), Counter()
    had_anns, has_anns = set(), set()
    for ann in coco["annotations"]:
        if ann["category_id"] in excluded:
            continue
        had_anns.add(ann["image_id"])
        new_id = id_map[ann["category_id"]]
        if new_id is None:
            discarded[original[ann["category_id"]]] += 1
            continue
        new_ann = dict(ann)
        new_ann["category_id"] = new_id
        kept.append(new_ann)
        per_final[final[new_id]] += 1
        has_anns.add(ann["image_id"])

    new_coco = {k: copy.deepcopy(v) for k, v in coco.items()
                if k not in ("categories", "annotations")}
    new_coco["categories"] = [{"id": i, "name": n, "supercategory": "none"}
                              for i, n in final.items()]
    new_coco["annotations"] = kept
    all_images = {img["id"] for img in coco["images"]}
    stats = {
        "final_categories": {str(i): n for i, n in final.items()},
        "instances_discarded": dict(sorted(discarded.items())),
        "instances_per_final_class": {n: per_final[n] for n in final.values()},
        "images_emptied": len(had_anns - has_anns),
        "images_without_annotations": len(all_images - had_anns),
    }
    return new_coco, stats


class CocoDetectionDataset(Dataset):
    """Un split de un dataset de detección anotado en COCO.

    Argumentos:
        images_dir: Carpeta con las imágenes del split.
        ann_json_path: Ruta al JSON ``instances`` de COCO del split.
        skip_empty: Si es True (por defecto), descarta imágenes sin cajas útiles
            en vez de entregarlas vacías; Faster R-CNN entrena más estable si cada
            elemento del lote tiene al menos un positivo.
        with_masks: Si es True, entrega también ``masks`` de forma ``(N, H, W)``
            rasterizadas de los polígonos, como requiere Mask R-CNN.
        exclude_category_ids: Ids de categoría que no son clases reales y se
            quitan de ``categories`` y del conteo de clases.
        transforms: Función opcional ``(image, target) -> (image, target)``
            aplicada al cargar, para aumentación.
        class_map: Tabla opcional nombre original -> nombre final (o ``None``),
            aplicada al cargar con :func:`apply_class_map`. Las imágenes que
            quedan sin anotaciones se tratan como vacías; ``class_map_stats``
            dice cuántas.
        final_classes: Conjunto fijo opcional de clases finales (solo con
            ``class_map``); ver :func:`final_categories`.

    Atributos:
        coco_gt: El dict COCO (quizá remapeado). Úsalo como verdad de referencia
            en COCOeval, no el JSON en disco: con un mapa de clases los ids del
            archivo ya no coinciden con los del modelo.
        class_map_stats: Estadísticas de :func:`apply_class_map`, o ``None``.
    """

    def __init__(
        self,
        images_dir: str,
        ann_json_path: str,
        skip_empty: bool = True,
        with_masks: bool = False,
        exclude_category_ids: Iterable[int] = (),
        transforms=None,
        class_map: Optional[Mapping[str, Optional[str]]] = None,
        final_classes: Optional[Iterable[str]] = None,
    ):
        self.images_dir = images_dir
        self.ann_json_path = ann_json_path
        self.with_masks = with_masks
        self.transforms = transforms

        with open(ann_json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        excluded = set(exclude_category_ids)
        self.class_map = dict(class_map) if class_map is not None else None
        self.class_map_stats = None
        if class_map is not None:
            coco, self.class_map_stats = apply_class_map(coco, class_map, excluded, final_classes)
            excluded = set()
        self.coco_gt = coco
        self.categories = {
            c["id"]: c["name"] for c in coco["categories"] if c["id"] not in excluded
        }
        if not self.categories:
            raise ValueError(f"{ann_json_path}: no categories left after exclusions")
        self.num_classes = max(self.categories) + 1  # +1 por la clase de fondo 0

        anns_by_image_id = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["category_id"] in excluded:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            anns_by_image_id[ann["image_id"]].append(ann)

        self.samples = []
        for img in coco["images"]:
            anns = anns_by_image_id.get(img["id"], [])
            if skip_empty and not anns:
                continue
            self.samples.append((img["id"], img["file_name"], img["width"], img["height"], anns))

    def __len__(self):
        return len(self.samples)

    @property
    def coco_image_ids(self):
        """Ids de imagen COCO de origen de las muestras que pasaron el filtro.

        ``COCOeval`` se limita a ellos, así un split recortado o filtrado no se
        evalúa contra imágenes que nunca pasaron por el modelo.
        """
        return [sample[0] for sample in self.samples]

    def __getitem__(self, idx):
        image_id, file_name, width, height, anns = self.samples[idx]
        image = Image.open(os.path.join(self.images_dir, file_name)).convert("RGB")
        image = F.to_tensor(image)

        boxes, labels, areas, iscrowd, masks = [], [], [], [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))
            if self.with_masks:
                masks.append(polygons_to_mask(ann["segmentation"], height, width))

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            # El id de imagen COCO de origen, no la posición en este dataset, para
            # poder evaluar las predicciones contra el archivo de anotaciones original.
            "image_id": image_id,
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64),
        }
        if self.with_masks:
            stacked = np.stack(masks) if masks else np.zeros((0, height, width), np.uint8)
            target["masks"] = torch.as_tensor(stacked, dtype=torch.uint8)

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target


def build_dataset(cfg, split: str, data_root: str = None, use_class_map: bool = True,
                  **kwargs) -> CocoDetectionDataset:
    """Construye el dataset de un split de un :class:`DetectorConfig`.

    Argumentos:
        use_class_map: Aplica ``cfg.class_map`` (si existe). False carga las
            categorías originales, p. ej. para reproducir ``car_parts/v1``.
    """
    images_dir, ann_path = cfg.split_paths(split, data_root)
    return CocoDetectionDataset(
        images_dir,
        ann_path,
        with_masks=cfg.with_masks,
        exclude_category_ids=cfg.exclude_category_ids,
        class_map=cfg.class_map if use_class_map else None,
        final_classes=cfg.final_classes if use_class_map else None,
        **kwargs,
    )


def collate_fn(batch):
    """Agrupa pares (imagen, target) con distinto número de objetos."""
    return tuple(zip(*batch))
