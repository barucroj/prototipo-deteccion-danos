"""CLI entrypoint: train the 10-class car_parts Mask R-CNN (Roboflow + HITL) on the M1 v2 data.

Needs ``scripts/preprocess_training_data.py`` first (``data/processed/partes``).
The images are already preprocessed: do not pass ``--preprocess``. Default
output ``models/checkpoints/car_parts/v4_mix_m1v2``.

Usage:
    python -m src.m2_parts.train_masks_mix_m1v2 --epochs 12 --output DIR ...
"""

from src.detection_common import trainer
from src.m2_parts.config import MASK_MIX_M1V2_CONFIG

if __name__ == "__main__":
    trainer.main(MASK_MIX_M1V2_CONFIG)
