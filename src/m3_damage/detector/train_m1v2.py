"""Punto de entrada CLI: entrena el detector de daños (CarDD) con los datos de M1 v2.

Requiere correr antes ``scripts/preprocess_training_data.py`` (``data/processed/danos``).
Las imágenes ya vienen preprocesadas: no pases ``--preprocess``. Salida por
defecto ``models/checkpoints/damage/v3_m1v2``.

Uso:
    python -m src.m3_damage.detector.train_m1v2 [--epochs N] [--output DIR] ...
"""

from src.detection_common import trainer
from src.m3_damage.detector.config import CONFIG_M1V2

if __name__ == "__main__":
    trainer.main(CONFIG_M1V2)
