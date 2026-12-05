"""Punto de entrada CLI: entrena la Mask R-CNN car_parts de 10 clases solo con Roboflow (``car_parts/v3_10c``).

Mismo entrenador y receta que ``train_masks.py`` (``car_parts/v2``). Entrenamiento:
train de Roboflow; elección de época: val de Roboflow + val de HITL (los archivos
mixtos de :mod:`src.m2_parts.mix_dataset`, que deben existir). Contraparte de
``train_masks_mix`` (``car_parts/v3_mix``), que solo difiere en las imágenes de
entrenamiento. Salida por defecto ``models/checkpoints/car_parts/v3_10c``.

Uso:
    python -m src.m2_parts.train_masks_10c --epochs 12 --output DIR ...
"""

from src.detection_common import trainer
from src.m2_parts.config import MASK_10_CONFIG

if __name__ == "__main__":
    trainer.main(MASK_10_CONFIG)
