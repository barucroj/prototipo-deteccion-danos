"""Arquitecturas de detección, por transferencia de aprendizaje desde pesos COCO.

Hay dos, ambas sobre un backbone ResNet50-FPN v2:

- ``faster_rcnn``: solo cajas. La usa ``car_parts/v1`` (``car_parts.config.CONFIG``);
  se conserva para que ese modelo siga siendo reproducible.
- ``mask_rcnn``: cajas y máscaras por instancia. La usa el detector de daños (un
  rayón es largo, delgado y diagonal, así que su caja es casi todo fondo) y
  ``car_parts/v2`` (``car_parts.config.MASK_CONFIG``), porque M3 asigna cada daño
  a una parte cruzando sus máscaras.

Ambas parten de pesos preentrenados en COCO con las cabezas ajustadas al número
de clases. Con cientos o pocos miles de imágenes, afinar un backbone preentrenado
es lo que las hace viables.
"""

from __future__ import annotations

from torch import nn
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

ARCHITECTURES = ("faster_rcnn", "mask_rcnn")

#: Ancho de canales ocultos de la cabeza de máscara de reemplazo (el de torchvision).
MASK_PREDICTOR_HIDDEN_DIM = 256


def build_faster_rcnn(num_classes: int, pretrained: bool = True):
    """Faster R-CNN ResNet50-FPN v2 con su cabeza de cajas ajustada a ``num_classes``."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def build_mask_rcnn(num_classes: int, pretrained: bool = True):
    """Mask R-CNN ResNet50-FPN v2 con las cabezas de cajas y de máscaras ajustadas."""
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    mask_in_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_in_features, MASK_PREDICTOR_HIDDEN_DIM, num_classes
    )
    return model


def set_input_size(model, min_size=None, max_size=None) -> tuple:
    """Cambia el tamaño al que ``GeneralizedRCNNTransform`` lleva cada imagen.

    torchvision usa por defecto un lado corto de 800 px con lado largo máximo de
    1333, así una imagen de 1920x1080 llega a ~1333x750. Valores mayores conservan
    más detalle (rayones finos) a costa de memoria GPU y tiempo.

    Devuelve:
        ``(min_size, max_size)`` en uso.
    """
    if min_size is not None:
        model.transform.min_size = (int(min_size),)
    if max_size is not None:
        model.transform.max_size = int(max_size)
    return int(model.transform.min_size[0]), int(model.transform.max_size)


def build_model(num_classes: int, arch: str = "faster_rcnn", pretrained: bool = True):
    """Construye un detector de ``num_classes`` clases (fondo incluido).

    Argumentos:
        num_classes: Clases totales, fondo incluido (48 para 47 partes, 7 para
            los 6 daños de CarDD).
        arch: Una de :data:`ARCHITECTURES`.
        pretrained: Si es True, parte de pesos COCO y reemplaza las cabezas. Si es
            False, backbone aleatorio: solo útil en pruebas rápidas o al cargar un
            checkpoint que va a sobrescribir los pesos.

    Devuelve:
        Un modelo de detección de ``torchvision``.
    """
    if arch == "faster_rcnn":
        return build_faster_rcnn(num_classes, pretrained)
    if arch == "mask_rcnn":
        return build_mask_rcnn(num_classes, pretrained)
    raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHITECTURES}")


def freeze_batchnorm_stats(model) -> int:
    """Pone cada ``nn.BatchNorm2d`` en modo eval para que sus estadísticas dejen de actualizarse.

    Las R-CNN v2 usan ``nn.BatchNorm2d`` normal (69 capas en Mask R-CNN), no
    ``FrozenBatchNorm2d``; con ``model.train()`` su media y varianza se reestiman
    con lotes de 2 imágenes, incluso en ``conv1``/``layer1``, cuyos pesos están
    congelados. Así se conservan las estadísticas de COCO. Los pesos afines de
    las capas entrenables siguen aprendiendo. ``model.train()`` deshace esto, así
    que hay que llamarla después de cada ``model.train()``.

    Devuelve:
        El número de capas BatchNorm2d pasadas a eval.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            count += 1
    return count
