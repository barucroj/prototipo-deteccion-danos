"""Punto de entrada CLI: entrena el detector car_parts CON máscaras (Mask R-CNN).

Es el modelo que M3 necesita como entrada: por imagen, una lista de
``{clase de parte, score, caja, máscara}`` cuyas máscaras se cruzan con cada
máscara de daño para asignar daños a partes.

Uso:
    python -m src.m2_parts.train_masks [--epochs N]
        [--lr-step-size N] [--output DIR] [--seed N] [--no-augment] ...

Mismo entrenador que ``train.py`` (solo cajas, ``car_parts/v1``); solo cambia la
config: ``with_masks=True``, ``arch="mask_rcnn"``, salida por defecto
``models/checkpoints/car_parts/v2`` y ``best_model.pth`` elegido por AP de
máscara. ``--help`` muestra todas las banderas.

Avance mientras corre, desde otra terminal:
    python -m src.detection_common.watch models/checkpoints/car_parts/v2
"""

from src.detection_common import trainer
from src.m2_parts.config import MASK_CONFIG

if __name__ == "__main__":
    trainer.main(MASK_CONFIG)
