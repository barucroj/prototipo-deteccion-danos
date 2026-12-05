"""Punto de entrada CLI: entrena la Mask R-CNN car_parts de 10 clases con Roboflow + HITL (``car_parts/v3_mix``).

Entrenamiento: train de Roboflow (327) + train de HITL (802) en una etapa;
elección de época: val de Roboflow + val de HITL. Misma receta que
``train_masks_10c``; requiere los archivos mixtos de :mod:`src.m2_parts.mix_dataset`.
Salida por defecto ``models/checkpoints/car_parts/v3_mix``.

Uso:
    python -m src.m2_parts.train_masks_mix --epochs 12 --output DIR ...
"""

from src.detection_common import trainer
from src.m2_parts.config import MASK_MIX_CONFIG

if __name__ == "__main__":
    trainer.main(MASK_MIX_CONFIG)
