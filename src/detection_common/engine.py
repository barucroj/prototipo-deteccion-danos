"""Ciclos de entrenamiento y evaluación, compartidos por ambos detectores.

La métrica aquí es un mAP@0.5 propio (emparejamiento IoU voraz por clase, AP
interpolado en todos los puntos al estilo VOC). Es un respaldo para entornos sin
``pycocotools``; la métrica a reportar es el AP COCO de
:mod:`src.detection_common.coco_eval`. Sirve para comparar checkpoints, no para
compararse con cifras publicadas.

Se calcula sobre **cajas** en ambos detectores, también en el de daños: el mAP
de máscara no está implementado.
"""

from __future__ import annotations

from collections import defaultdict

import torch
from torchvision.ops import box_iou
from tqdm import tqdm

from src.detection_common.model import freeze_batchnorm_stats


def train_one_epoch(model, optimizer, data_loader, device, scaler=None, max_norm: float = None,
                    on_batch=None, freeze_bn: bool = False):
    """Corre una época de entrenamiento. Devuelve la pérdida total media por lote.

    Argumentos:
        scaler: ``torch.amp.GradScaler`` opcional. Con él, el paso hacia adelante
            corre en autocast: casi reduce a la mitad la memoria de activaciones,
            lo que permite Mask R-CNN con imágenes CarDD de ~1000 px en 6 GB.
        max_norm: Umbral opcional de recorte de la norma del gradiente.
        on_batch: Callback opcional ``on_batch(batch_index, loss, loss_components)``
            tras cada lote (``loss_components`` mapea cada término, p. ej.
            ``loss_mask``, a su valor). El entrenador lo usa para ``status.json``.
        freeze_bn: Si es True, las capas BatchNorm2d quedan en modo eval
            (estadísticas congeladas) mientras el resto entrena; ver
            :func:`src.detection_common.model.freeze_batchnorm_stats`.
    """
    model.train()
    if freeze_bn:
        freeze_batchnorm_stats(model)
    total_loss = 0.0
    num_batches = 0
    use_amp = scaler is not None

    pbar = tqdm(data_loader, desc="Training", leave=True, unit="batch")
    for batch_index, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]

        with torch.amp.autocast(device.type, enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        optimizer.zero_grad()
        if use_amp:
            scaler.scale(loss).backward()
            if max_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        if on_batch is not None:
            on_batch(batch_index, loss.item(), {k: v.item() for k, v in loss_dict.items()})

    return total_loss / max(num_batches, 1)


def _voc_average_precision(recalls, precisions):
    """Precisión promedio interpolada en todos los puntos (estilo VOC 2010+) de una clase."""
    recalls = [0.0] + list(recalls) + [1.0]
    precisions = [0.0] + list(precisions) + [0.0]

    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    ap = 0.0
    for i in range(1, len(recalls)):
        if recalls[i] != recalls[i - 1]:
            ap += (recalls[i] - recalls[i - 1]) * precisions[i]
    return ap


@torch.no_grad()
def evaluate(model, data_loader, device, iou_threshold: float = 0.5, score_threshold: float = 0.05):
    """mAP de cajas simplificado a ``iou_threshold`` sobre un loader de validación o prueba.

    Devuelve:
        (mean_ap, per_class_ap), donde ``per_class_ap`` mapea id de categoría a
        su AP (se omiten las clases ausentes en la referencia).
    """
    model.eval()

    detections_by_class = defaultdict(list)  # etiqueta -> [(score, es_verdadero_positivo), ...]
    num_ground_truth_by_class = defaultdict(int)

    pbar = tqdm(data_loader, desc="Evaluating", leave=True, unit="batch")
    for images, targets in pbar:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
        outputs = model(images)

        for target, output in zip(targets, outputs):
            gt_boxes = target["boxes"]
            gt_labels = target["labels"]
            matched = torch.zeros(len(gt_boxes), dtype=torch.bool)

            for label in gt_labels.tolist():
                num_ground_truth_by_class[label] += 1

            order = torch.argsort(output["scores"], descending=True)
            for i in order.tolist():
                score = output["scores"][i].item()
                if score < score_threshold:
                    continue
                label = output["labels"][i].item()

                candidate_idx = [
                    j for j in range(len(gt_boxes))
                    if gt_labels[j].item() == label and not matched[j]
                ]

                is_true_positive = 0
                if candidate_idx:
                    ious = box_iou(output["boxes"][i : i + 1], gt_boxes[candidate_idx])[0]
                    max_iou, max_pos = ious.max(0)
                    if max_iou.item() >= iou_threshold:
                        matched[candidate_idx[max_pos.item()]] = True
                        is_true_positive = 1

                detections_by_class[label].append((score, is_true_positive))

    per_class_ap = {}
    for label, gt_count in num_ground_truth_by_class.items():
        dets = sorted(detections_by_class.get(label, []), key=lambda d: -d[0])

        tp_cumulative = fp_cumulative = 0
        precisions, recalls = [], []
        for _, is_tp in dets:
            tp_cumulative += is_tp
            fp_cumulative += 1 - is_tp
            precisions.append(tp_cumulative / (tp_cumulative + fp_cumulative))
            recalls.append(tp_cumulative / gt_count)

        per_class_ap[label] = _voc_average_precision(recalls, precisions)

    mean_ap = sum(per_class_ap.values()) / len(per_class_ap) if per_class_ap else 0.0
    return mean_ap, per_class_ap
