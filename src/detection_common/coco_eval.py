"""Evaluación COCO estándar con ``pycocotools``.

Es la métrica que se cita en la tesis: la misma definición de AP del benchmark
COCO y de los artículos sobre CarDD, así que es comparable con lo publicado. El
mAP@0.5 propio de :mod:`src.detection_common.engine` queda como respaldo sin
``pycocotools``; sus cifras NO son comparables con estas.

Admite IoU ``bbox`` y ``segm``. El detector de daños se evalúa con ambos: el AP
de máscara mide mejor qué tan bien se ubica un rayón delgado y diagonal.
"""

from __future__ import annotations

import contextlib
import copy
import io as _io

import numpy as np
import torch
from tqdm import tqdm

try:
    from pycocotools import mask as mask_utils
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    PYCOCOTOOLS_AVAILABLE = True
except ImportError:  # pragma: no cover
    PYCOCOTOOLS_AVAILABLE = False

#: Índice de cada estadística resumen en ``COCOeval.stats``.
STAT_NAMES = (
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large",
)


def load_coco_gt(gt):
    """Objeto ``COCO`` de verdad de referencia desde una ruta JSON o un dict COCO en memoria.

    Pasa el dict ``coco_gt`` del dataset cuando un mapa de clases reescribió las
    categorías: el archivo en disco conserva los ids originales.

    El dict se copia a fondo: ``COCOeval`` con ``iouType="segm"`` reescribe cada
    ``segmentation`` (polígonos -> RLE) y el dataset comparte esos dicts; sin la
    copia, el ``__getitem__`` de la siguiente época encontraría RLE y fallaría.
    """
    with contextlib.redirect_stdout(_io.StringIO()):
        if isinstance(gt, dict):
            coco = COCO()
            coco.dataset = copy.deepcopy(gt)
            coco.createIndex()
        else:
            coco = COCO(gt)
    return coco


def _encode_mask(mask: np.ndarray) -> dict:
    """Codifica en RLE una máscara binaria HxW para el IoU ``segm`` de COCOeval."""
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


@torch.no_grad()
def collect_detections(model, data_loader, device, with_masks: bool = False,
                       score_threshold: float = 0.0, on_batch=None):
    """Corre el modelo sobre un loader y devuelve las detecciones en formato COCO.

    Argumentos:
        score_threshold: Se descartan las detecciones con menor score. Déjalo en
            0 para evaluar: el AP integra toda la curva precisión/recall y filtrar
            solo quita recall.
        on_batch: Callback opcional de progreso ``on_batch(batch_index)``.
    """
    model.eval()
    detections = []

    pbar = tqdm(data_loader, desc="Evaluating", leave=True, unit="batch")
    for batch_index, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            image_id = int(target["image_id"])
            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            masks = output["masks"].cpu().numpy() if with_masks and "masks" in output else None

            for i in range(len(scores)):
                if scores[i] < score_threshold:
                    continue
                x1, y1, x2, y2 = boxes[i]
                det = {
                    "image_id": image_id,
                    "category_id": int(labels[i]),
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(scores[i]),
                }
                if masks is not None:
                    det["segmentation"] = _encode_mask(masks[i, 0] >= 0.5)
                detections.append(det)

        if on_batch is not None:
            on_batch(batch_index)

    return detections


def category_stats(coco_eval) -> dict:
    """AP, AP50, AP75, AR@100 e instancias de referencia por categoría de un ``COCOeval`` acumulado.

    Mismas definiciones que el resumen (todas las áreas; ``maxDets`` 100). Una
    categoría sin referencia en las imágenes evaluadas recibe ``None`` en todo,
    así sigue en el registro.

    Devuelve:
        ``{category_name: {"AP", "AP50", "AP75", "AR_100", "instances"}}``.
    """
    params = coco_eval.params
    precision = coco_eval.eval["precision"]  # (iou, recall, categoría, área, max_dets)
    recall = coco_eval.eval["recall"]        # (iou, categoría, área, max_dets)
    iou = np.asarray(params.iouThrs)
    img_ids = set(params.imgIds)
    out = {}
    for index, category_id in enumerate(params.catIds):
        name = coco_eval.cocoGt.cats[category_id]["name"]
        instances = sum(1 for a in coco_eval.cocoGt.anns.values()
                        if a["category_id"] == category_id and a["image_id"] in img_ids
                        and not a.get("iscrowd", 0))

        def mean(values):
            values = values[values > -1]
            return float(np.mean(values)) if values.size else None

        out[name] = {
            "AP": mean(precision[:, :, index, 0, -1]),
            "AP50": mean(precision[np.isclose(iou, 0.5), :, index, 0, -1]),
            "AP75": mean(precision[np.isclose(iou, 0.75), :, index, 0, -1]),
            "AR_100": mean(recall[:, index, 0, -1]),
            "instances": instances,
        }
    return out


def evaluate_coco(model, data_loader, device, ann_json_path: str,
                  image_ids=None, with_masks: bool = False, verbose: bool = True,
                  on_batch=None, per_class: dict = None):
    """AP COCO estándar de un split.

    Argumentos:
        ann_json_path: Verdad de referencia: ruta al JSON COCO del split o el dict
            ``coco_gt`` del dataset (obligatorio con mapa de clases).
        image_ids: Limita la evaluación a estos ids de imagen COCO. Necesario si
            el dataset descartó imágenes (``skip_empty``) o se recortó; si no, las
            faltantes cuentan como falsos negativos.
        with_masks: Calcula también el AP ``segm``.
        on_batch: Callback opcional de progreso por lote; ver
            :func:`collect_detections`.
        per_class: Dict opcional que se llena con ``{iou_type:``
            :func:`category_stats` ``}`` de la misma evaluación (sin inferir
            de nuevo).

    Devuelve:
        ``{iou_type: {stat_name: value}}``, p. ej.
        ``{"bbox": {"AP": 0.41, "AP50": 0.63, ...}}``. Dict vacío si el modelo
        no produjo detecciones.
    """
    if not PYCOCOTOOLS_AVAILABLE:  # pragma: no cover
        raise ImportError("pycocotools is not installed; use engine.evaluate() instead")

    detections = collect_detections(model, data_loader, device, with_masks=with_masks,
                                    on_batch=on_batch)
    if not detections:
        print("  (no detections produced — skipping COCO evaluation)")
        return {}

    coco_gt = load_coco_gt(ann_json_path)
    with contextlib.redirect_stdout(_io.StringIO()):
        coco_dt = coco_gt.loadRes(detections)

    iou_types = ["bbox"] + (["segm"] if with_masks else [])
    results = {}

    for iou_type in iou_types:
        coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
        if image_ids is not None:
            coco_eval.params.imgIds = list(image_ids)

        buffer = _io.StringIO()
        with contextlib.redirect_stdout(buffer):
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

        results[iou_type] = {
            name: float(coco_eval.stats[i]) for i, name in enumerate(STAT_NAMES)
        }
        if per_class is not None:
            per_class[iou_type] = category_stats(coco_eval)
        if verbose:
            print(f"\n  --- COCO {iou_type} ---")
            print(buffer.getvalue().rstrip())

    return results


def per_category_ap(model, data_loader, device, ann_json_path: str, categories,
                    image_ids=None, iou_type: str = "bbox"):
    """AP@0.5:0.95 por categoría, para ver en qué clases falla el modelo.

    Devuelve:
        ``{category_name: ap}``; una categoría sin referencia en el split da
        ``nan`` y se omite.
    """
    detections = collect_detections(model, data_loader, device,
                                    with_masks=(iou_type == "segm"))
    if not detections:
        return {}

    coco_gt = load_coco_gt(ann_json_path)
    with contextlib.redirect_stdout(_io.StringIO()):
        coco_dt = coco_gt.loadRes(detections)
        coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
        if image_ids is not None:
            coco_eval.params.imgIds = list(image_ids)
        coco_eval.evaluate()
        coco_eval.accumulate()

    # precision tiene forma (umbrales_iou, recall, categoría, área, max_dets)
    precision = coco_eval.eval["precision"]
    out = {}
    for index, category_id in enumerate(coco_eval.params.catIds):
        values = precision[:, :, index, 0, -1]
        values = values[values > -1]
        if values.size:
            out[categories.get(category_id, str(category_id))] = float(np.mean(values))
    return out
