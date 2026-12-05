"""Punto de entrada CLI: entrena el detector de daños.

Uso:
    python -m src.m3_damage.detector.train [--data-root DIR] [--output DIR]
        [--epochs N] [--batch-size N] [--lr LR] [--device cpu|cuda]
        [--no-amp] [--max-train-images N]

La lógica vive en :mod:`src.detection_common.trainer`; este archivo solo aporta
la config del dataset. ``--help`` muestra todas las banderas.
"""

from src.detection_common import trainer
from src.m3_damage.detector.config import CONFIG

if __name__ == "__main__":
    trainer.main(CONFIG)
