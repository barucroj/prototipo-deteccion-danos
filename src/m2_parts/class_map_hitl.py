"""Mapa a diez clases para las imágenes de partes de Humans in the Loop (por nombre original).

Títulos originales como en el ``meta.json`` del dataset (21 clases). Las clases e
ids finales son los de Roboflow (:data:`src.m2_parts.class_map_10.FINAL_CLASSES`,
forzados con ``final_classes``), así los modelos de ambos coinciden.

Criterio de etiquetado, según la muestra visual
(``models/checkpoints/car_parts/_muestra_hitl_10c``, 2026-11-06):

- door **incluye** su ventana y casi siempre el espejo en las etiquetas
  originales, a diferencia de Roboflow (hallado el 2026-11-06 midiendo traslapes;
  la primera revisión visual se equivocó). La conversión los resta
  (:func:`src.m2_parts.hitl_dataset.fix_door`, opción A); el marco sobre la
  ventana queda en la puerta (ver :data:`PENDING_DECISIONS`);
- las ventanas laterales están etiquetadas (``Back-window`` incluye el cristal de aleta);
- ``Fender`` es la salpicadera delantera y ``Quarter-panel`` el panel trasero
  alrededor de la rueda trasera (``back_fender`` de Roboflow); ``Rocker-panel``
  es el estribo bajo las puertas (descartado);
- wheel es la rueda completa (llanta y rin), como ``wheel`` + ``tire`` fusionados
  en Roboflow;
- light: solo existen ``Headlight`` y ``Tail-light``; faros de niebla y
  direccionales **no** se etiquetan. Decidido el 2026-11-06: light son faros y
  calaveras en todos los mapas, así que también se descartan los de Roboflow
  (:mod:`src.m2_parts.class_map_10`).
"""

from __future__ import annotations

from src.m2_parts.class_map_10 import FINAL_CLASSES

CLASS_MAP_HITL = {
    # defensa
    "Front-bumper": "bumper", "Back-bumper": "bumper",
    # puerta
    "Front-door": "door", "Back-door": "door",
    # cristal
    "Windshield": "glass", "Back-windshield": "glass",
    "Front-window": "glass", "Back-window": "glass",
    # luz
    "Headlight": "light", "Tail-light": "light",
    # salpicadera
    "Fender": "fender", "Quarter-panel": "fender",
    # rueda
    "Front-wheel": "wheel", "Back-wheel": "wheel",
    # uno a uno
    "Hood": "hood", "Trunk": "trunk", "Mirror": "mirror", "Grille": "grille",
    # descartadas
    "License-plate": None, "Roof": None, "Rocker-panel": None,
}

#: Diferencias de etiquetado con Roboflow aún abiertas. Resueltas el 2026-11-06: light
#: (solo faros y calaveras), door (ventana y espejo restados, opción A,
#: y el marco de la ventana cortado en la línea de cintura) y wheel (rin de Roboflow
#: descartado, una instancia por rueda).
PENDING_DECISIONS = {}

__all__ = ["CLASS_MAP_HITL", "CLASS_MAP_MIX", "FINAL_CLASSES", "MIX_SEPARATOR", "PENDING_DECISIONS", "prefixed"]

#: Separador entre la fuente y el nombre original en el dataset mixto
#: (``roboflow/back_bumper``, ``hitl/Back-bumper``): las dos fuentes no comparten
#: nombres de categoría, pero el prefijo permite auditar el mapa por origen.
MIX_SEPARATOR = "/"


def prefixed(class_map, prefix: str):
    """``class_map`` con cada nombre original como ``<prefix>/<name>``."""
    return {f"{prefix}{MIX_SEPARATOR}{name}": target for name, target in class_map.items()}


def _mix_map():
    from src.m2_parts.class_map_10 import CLASS_MAP_ROBOFLOW
    return {**prefixed(CLASS_MAP_ROBOFLOW, "roboflow"), **prefixed(CLASS_MAP_HITL, "hitl")}


#: Mapa del dataset mixto Roboflow + HITL (:mod:`src.m2_parts.mix_dataset`).
CLASS_MAP_MIX = _mix_map()
