"""Punto de entrada CLI: corre el detector de daños entrenado sobre imágenes.

Uso:
    python -m src.m3_damage.detector.predict <checkpoint.pth> <input_dir>
        <output_dir> [-n N] [--score-threshold T]

Escribe copias anotadas para revisión visual. La lógica vive en
:mod:`src.detection_common.predict`; este archivo solo aporta la config del dataset.
"""

from src.detection_common import predict
from src.m3_damage.detector.config import CONFIG

if __name__ == "__main__":
    predict.main(CONFIG)
