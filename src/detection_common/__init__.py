"""Pipeline de detección compartido del prototipo.

Dos detectores comparten este paquete:

- :mod:`src.m2_parts`: partes del auto (dataset de Roboflow). Indica *qué parte
  del auto* es una región.
- :mod:`src.m3_damage.detector`: 6 tipos de daño (CarDD), Mask R-CNN, cajas y
  máscaras. Indica *qué daño* hay.

Todo lo independiente del dataset (dataset, construcción del modelo, ciclos de
entrenamiento y evaluación, CLI, dibujo) vive aquí; cada detector es solo un
:class:`~src.detection_common.config.DetectorConfig` y envoltorios de CLI.
"""
