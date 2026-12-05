"""Punto de entrada CLI: entrena la Mask R-CNN car_parts de 10 clases (Roboflow + HITL) con los datos de M1 v2.

Requiere correr antes ``scripts/preprocess_training_data.py`` (``data/processed/partes``).
Las imágenes ya vienen preprocesadas: no pases ``--preprocess``. Salida por
defecto ``models/checkpoints/car_parts/v4_mix_m1v2``.

Uso:
    python -m src.m2_parts.train_masks_mix_m1v2 --epochs 12 --output DIR ...
"""

from src.detection_common import trainer
from src.m2_parts.config import MASK_MIX_M1V2_CONFIG

if __name__ == "__main__":
    trainer.main(MASK_MIX_M1V2_CONFIG)
