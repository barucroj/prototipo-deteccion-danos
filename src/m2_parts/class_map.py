"""Mapa de las 47 clases de car-parts de Roboflow a las clases finales de M2.

Tabla nombre -> nombre (no ids) para auditarla leyéndola. ``None`` significa que
la clase se descarta: se quitan sus anotaciones y nunca llega al modelo. Los ids
finales los asigna :func:`src.detection_common.coco_dataset.final_categories`:
nombres finales en orden alfabético -> 1..N, con 0 para el fondo.

Decisión de diseño (2026-09-29): los pares izquierda/derecha se fusionan en una
clase. El nombre ya no dice de qué lado está la parte; M3 asigna cada daño a la
*instancia* con mayor traslape y M4 debe emparejar partes de A y B por clase *y*
posición en la imagen, no solo por nombre.

Los conteos de entrenamiento de abajo incluyen la aumentación de Roboflow: train
tiene 111 fotos reales x 3 copias, así "3 instancias" es una sola foto.

Cerrado el 2026-09-29: el usuario decidió las clases dudosas con la muestra visual
de ``models/checkpoints/car_parts/_muestra_clases/`` (ver el bloque "Decididas
con la muestra visual"). 29 clases finales.
"""

from __future__ import annotations

CLASS_MAP = {
    # Descartadas: menos de 10 instancias de entrenamiento (<= 2 fotos reales cada una).
    "air_intake": None,
    "left_side_door": None,
    "left_windowark": None,
    "right_windowark": None,
    "right_glass": None,
    "shield": None,

    # Izquierda/derecha fusionadas.
    "left_front_door": "front_door",
    "right_front_door": "front_door",
    "left_back_door": "back_door",
    "right_back_door": "back_door",
    "left_front_glass": "front_door_glass",
    "right_front_glass": "front_door_glass",
    "left_back_glass": "back_door_glass",
    "right_back_glass": "back_door_glass",
    "left_quater_glass": "quarter_glass",   # "quater" es el error de dedo del dataset
    "right_quarter_glass": "quarter_glass",
    "left_front_light": "headlight",
    "right_front_lights": "headlight",
    "left_back_lights": "taillight",
    "right_back_light": "taillight",
    "left_fog_light": "fog_light",
    "right_fog_lights": "fog_light",

    # Decididas con la muestra visual (usuario, 2026-09-29).
    "back_light": None,              # etiquetas inconsistentes (medallón o reflejante de la defensa)
    "fog_lights": "fog_light",       # misma parte que los faros de niebla izquierdo/derecho
    "front_glass": "windshield",     # el cristal del parabrisas
    "windshield": None,              # pese a su nombre, los limpiadores: descartada
    "bumper": "bumper",              # defensa delantera, separada de back_bumper
    "back_bumper": "back_bumper",
    "front_mirror": None,            # descartada
    "side_mirror": "side_mirror",

    # Sin cambio (solo se corrigen errores de dedo y plurales).
    "back_fender": "back_fender",
    "back_glass": "back_glass",
    "emblem": "emblem",
    "front_fender": "front_fender",
    "fuel_cover": "fuel_cover",
    "handle": "handle",
    "hood": "hood",
    "indicator_light": "indicator_light",
    "mudguard": "mudguard",
    "radiator": "radiator",
    "roof": "roof",
    "roof_trunk": "roof_trunk",
    "side_steps": "side_step",
    "step": "step",
    "tire": "tire",
    "trunk": "trunk",
    "wheel": "wheel",
}

#: Clases originales cuyo nombre final sigue provisional. Vacío: el mapa está cerrado.
PENDING_DECISIONS = {}
