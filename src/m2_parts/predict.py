"""Punto de entrada CLI: corre el detector car_parts entrenado sobre imágenes.

Uso:
    python -m src.m2_parts.predict <checkpoint.pth> <input_dir>
        <output_dir> [-n N] [--score-threshold T]

Escribe copias anotadas para revisión visual. La lógica vive en
:mod:`src.detection_common.predict`; este archivo solo aporta la config del dataset.
"""

from src.detection_common import predict
from src.m2_parts.config import CONFIG

if __name__ == "__main__":
    predict.main(CONFIG)
