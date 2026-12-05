"""Mapas de partes a diez clases para ``car_parts/v3_10c`` (por nombre original, no por id).

Clases finales: bumper, door, glass, light, fender, hood, trunk, mirror, wheel,
grille. Se fusionan izquierda/derecha, frente/atrás y todo tipo de cristal y luz:
el sistema solo recibe fotos de frente, lado y atrás, y M3 solo necesita saber en
qué parte cae un daño. Las partes pequeñas (manija, emblema, tapa de gasolina) y
los accesorios (techo, portaequipaje, estribos) se descartan (``None``).

Los ids finales los da :func:`src.detection_common.coco_dataset.final_categories`
(nombres finales en orden alfabético -> 1..10, 0 = fondo), como en el mapa de 29
clases, así que **no** siguen el orden de arriba.

:data:`CLASS_MAP_ROBOFLOW` cubre las 47 clases de Car-Parts de Roboflow. Cerrado
el 2026-11-06 tras la muestra visual (``models/checkpoints/car_parts/_muestra_clases_10c``):
``windshield`` se descarta (en Roboflow etiqueta los limpiadores; el cristal es
``front_glass``) y ``front_mirror`` se descarta.

**light = solo faros y calaveras** (decidido el 2026-11-06, para mezclar con las
imágenes de Humans in the Loop, que no etiquetan faros de niebla ni
direccionales): todo faro de niebla (``left_fog_light``, ``right_fog_lights``,
``fog_lights``) y ``indicator_light`` van a ``None``, aquí y por tanto en
:data:`MAP_V2_TO_10`. ``back_light`` también es ``None``: la muestra visual
enseña un reflejante de la defensa o el medallón, no una calavera
(``car_parts/v2`` ya la había descartado por lo mismo).

**wheel = la rueda completa, una instancia cada una** (decidido el 2026-11-06):
en Roboflow ``wheel`` es el rin, dentro de ``tire`` (la rueda completa; 615 de 624
rines de train están dentro de una llanta), así cada rueda eran dos instancias
anidadas mientras HITL tiene una. El rin va a ``None`` y ``tire`` es wheel.

:data:`MAP_V2_TO_10` lleva las 29 clases finales de ``car_parts/v2`` a estas
diez; se deriva de los dos mapas, así que no puede contradecirlos.

:data:`CLASS_MAP_CARPARTS_SEG` cubre las 23 clases de Carparts-Seg de Ultralytics
(``data/raw/carparts-seg.ndjson``), solo para la prueba externa
(``compare_10c --dataset carparts_seg``); Carparts-Seg no se usa para entrenar.
No etiqueta salpicadera ni parrilla, y de cristal solo parabrisas y medallón.
"""

from __future__ import annotations

FINAL_CLASSES = ("bumper", "door", "glass", "light", "fender", "hood", "trunk", "mirror", "wheel", "grille")

CLASS_MAP_ROBOFLOW = {
    # defensa
    "bumper": "bumper", "back_bumper": "bumper",
    # puerta
    "left_front_door": "door", "right_front_door": "door",
    "left_back_door": "door", "right_back_door": "door",
    # cristal
    "front_glass": "glass", "back_glass": "glass",
    "left_front_glass": "glass", "right_front_glass": "glass",
    "left_back_glass": "glass", "right_back_glass": "glass",
    "left_quater_glass": "glass", "right_quarter_glass": "glass",  # "quater" es el error de dedo del dataset
    # luz
    "left_front_light": "light", "right_front_lights": "light",
    "left_back_lights": "light", "right_back_light": "light",
    # no etiquetados en HITL: faros de niebla y direccionales (2026-11-06)
    "left_fog_light": None, "right_fog_lights": None, "fog_lights": None,
    "indicator_light": None,
    # salpicadera
    "front_fender": "fender", "back_fender": "fender",
    # uno a uno
    "hood": "hood", "trunk": "trunk", "side_mirror": "mirror",
    "tire": "wheel", "radiator": "grille",
    "wheel": None,  # el rin, dentro de su llanta: una instancia por rueda, como en HITL (2026-11-06)
    # decidido con la muestra visual (2026-11-06)
    "windshield": None,  # los limpiadores, no el cristal
    "back_light": None,  # reflejante de la defensa o medallón, no una calavera
    "front_mirror": None,
    "mudguard": None,
    # descartadas
    "air_intake": None, "left_side_door": None, "left_windowark": None,
    "right_windowark": None, "right_glass": None, "shield": None,
    "roof": None, "roof_trunk": None, "emblem": None, "handle": None,
    "fuel_cover": None, "side_steps": None, "step": None,
}

#: Entradas pendientes de decidir con la muestra visual (ninguna desde 2026-11-06).
PENDING_VISUAL_CHECK = ()

CLASS_MAP_CARPARTS_SEG = {
    "front_bumper": "bumper", "back_bumper": "bumper",
    "front_door": "door", "back_door": "door", "front_left_door": "door",
    "front_right_door": "door", "back_left_door": "door", "back_right_door": "door",
    "front_glass": "glass", "back_glass": "glass",
    "front_light": "light", "back_light": "light", "front_left_light": "light",
    "front_right_light": "light", "back_left_light": "light", "back_right_light": "light",
    "hood": "hood", "trunk": "trunk", "tailgate": "trunk",
    "left_mirror": "mirror", "right_mirror": "mirror", "wheel": "wheel",
    "object": None,
}


def compose_maps(first, second):
    """``{nombre final en first: nombre final en second}`` por sus nombres originales comunes.

    Lanza error si una clase de ``first`` se partiera en dos clases de
    ``second``: entonces la composición no es un mapa.
    """
    out = {}
    for original, middle in first.items():
        if middle is None:
            continue
        target = second[original]
        if middle in out and out[middle] != target:
            raise ValueError(f"{middle!r} maps to both {out[middle]!r} and {target!r}")
        out[middle] = target
    return out


def _v2_to_10():
    from src.m2_parts.class_map import CLASS_MAP
    return compose_maps(CLASS_MAP, CLASS_MAP_ROBOFLOW)


#: Las 29 clases finales de ``car_parts/v2`` -> las diez clases (o ``None``).
MAP_V2_TO_10 = _v2_to_10()
