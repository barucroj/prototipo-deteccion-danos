"""CLI entrypoint: train the damage detector (CarDD) on the M1 v2 data.

Needs ``scripts/preprocess_training_data.py`` first (``data/processed/danos``).
The images are already preprocessed: do not pass ``--preprocess``. Default
output ``models/checkpoints/damage/v3_m1v2``.

Usage:
    python -m src.m3_damage.detector.train_m1v2 [--epochs N] [--output DIR] ...
"""

from src.detection_common import trainer
from src.m3_damage.detector.config import CONFIG_M1V2

if __name__ == "__main__":
    trainer.main(CONFIG_M1V2)
