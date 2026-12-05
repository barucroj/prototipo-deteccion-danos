"""Aumentación de datos durante el entrenamiento, para ambos detectores.

Solo se aplica al split de entrenamiento. Nunca a validación ni prueba: la
métrica se mide sobre imágenes reales o deja de ser comparable entre corridas.

Cada transformación reescribe el target junto con la imagen. Ese es el riesgo de
aumentar en detección: si una imagen volteada conserva cajas sin voltear, el
modelo aprende etiquetas erróneas en silencio. Por eso hay pruebas que verifican
que cajas y máscaras sigan sobre el objeto.

Transformaciones elegidas:

- Volteo horizontal: un auto en espejo sigue siendo válido, así casi se duplica
  el dataset. Es la más valiosa, sobre todo para las 333 imágenes de car-parts.
- Variación de brillo, contraste y saturación: las fotos de renta las toman no
  expertos con la luz que haya; es la variación real del dominio.

Excluidas a propósito: volteos verticales y rotaciones grandes (un auto de cabeza
no ocurre aquí y solo enseña ruido) y recortes aleatorios (pueden partir un rayón
y dejar una anotación que ya no describe la imagen).
"""

from __future__ import annotations

import random

import torch
from torchvision.transforms import ColorJitter


class Compose:
    """Encadena transformaciones que reciben y devuelven ``(image, target)``."""

    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, image, target):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target

    def __repr__(self):
        inner = ", ".join(repr(t) for t in self.transforms)
        return f"Compose([{inner}])"


class RandomHorizontalFlip:
    """Refleja la imagen con sus cajas y máscaras con probabilidad ``p``.

    Las cajas son xyxy en píxeles, así el espejo lleva ``[x1, x2]`` a
    ``[W - x2, W - x1]``: las coordenadas se intercambian, por eso no basta una
    resta por esquina.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, image, target):
        if random.random() >= self.p:
            return image, target

        width = image.shape[-1]
        image = image.flip(-1)

        target = dict(target)
        boxes = target["boxes"]
        if boxes.numel():
            flipped = boxes.clone()
            flipped[:, 0] = width - boxes[:, 2]
            flipped[:, 2] = width - boxes[:, 0]
            target["boxes"] = flipped

        if "masks" in target and target["masks"].numel():
            target["masks"] = target["masks"].flip(-1)

        return image, target

    def __repr__(self):
        return f"RandomHorizontalFlip(p={self.p})"


class RandomPhotometricJitter:
    """Altera al azar brillo, contraste y saturación.

    La geometría no cambia, así el target pasa igual. El tono no se toca a
    propósito: recolorear un auto no refleja la captura real y borraría las
    pistas de color que separan un rayón oxidado de una sombra.
    """

    def __init__(self, brightness: float = 0.3, contrast: float = 0.3,
                 saturation: float = 0.2, p: float = 0.5):
        self.p = p
        self.jitter = ColorJitter(brightness=brightness, contrast=contrast,
                                  saturation=saturation)

    def __call__(self, image, target):
        if random.random() >= self.p:
            return image, target
        # ColorJitter puede sacar valores de [0, 1]; los backbones de detección
        # esperan el mismo rango que produce el dataset.
        return self.jitter(image).clamp_(0.0, 1.0), target

    def __repr__(self):
        return f"RandomPhotometricJitter(p={self.p})"


def build_train_transforms(hflip_prob: float = 0.5, jitter_prob: float = 0.5,
                           brightness: float = 0.3, contrast: float = 0.3,
                           saturation: float = 0.2):
    """Pipeline de aumentación por defecto para ambos detectores.

    Devuelve ``None`` si todas las probabilidades son cero, así quien llama puede
    pasarlo directo al dataset como "sin aumentación".
    """
    transforms = []
    if hflip_prob > 0:
        transforms.append(RandomHorizontalFlip(hflip_prob))
    if jitter_prob > 0:
        transforms.append(RandomPhotometricJitter(brightness, contrast,
                                                  saturation, jitter_prob))
    return Compose(transforms) if transforms else None
