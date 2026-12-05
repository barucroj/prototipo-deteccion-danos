"""Empareja las instancias de partes de la imagen A con las de la B (módulo M4 de la tesis).

M2 fusiona los pares izquierda/derecha en una clase (``front_door``), así dos
partes de la misma clase pueden estar en una foto y el nombre no basta para
distinguirlas. Las partes se emparejan por clase según la posición del centro de
su caja, normalizada al tamaño de cada imagen para que A y B puedan diferir en
resolución.

El protocolo de captura garantiza que A y B muestran la misma vista del auto;
``max_distance`` solo absorbe pequeñas diferencias de encuadre.

Trabaja sobre los reportes JSON de M3 (``partes`` con ``id``, ``clase_parte`` y
``bbox``), así se prueba sin modelos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.m4_comparison.matching import match_points

#: Distancia máxima entre centros de caja normalizados de la misma parte en A y B.
#: Sin calibrar: aún no hay pares A/B con referencia.
DEFAULT_PART_MAX_DISTANCE = 0.25


@dataclass(frozen=True)
class PartMatch:
    """Una instancia de parte vista en ambas imágenes."""

    clase_parte: str
    parte_id_a: str
    parte_id_b: str
    distancia: float


@dataclass
class PartMatching:
    """Resultado de emparejar las partes de A y B.

    ``solo_a`` / ``solo_b`` guardan los ids de partes sin contraparte: ocultas o no
    detectadas por M2 en la otra imagen, o más lejos que ``max_distance``.
    """

    pares: List[PartMatch]
    solo_a: List[str]
    solo_b: List[str]

    def a_to_b(self) -> Dict[str, str]:
        """Id de parte en A -> id de la parte emparejada en B."""
        return {m.parte_id_a: m.parte_id_b for m in self.pares}

    def swapped(self) -> "PartMatching":
        """El mismo emparejamiento visto desde B (B hace de A y A de B)."""
        return PartMatching([PartMatch(m.clase_parte, m.parte_id_b, m.parte_id_a, m.distancia) for m in self.pares],
                            solo_a=list(self.solo_b), solo_b=list(self.solo_a))


def box_center(bbox, width: float, height: float) -> Tuple[float, float]:
    """Centro de una caja ``[x1, y1, x2, y2]``, normalizado al tamaño de la imagen."""
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return (x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height


def match_parts(report_a: dict, report_b: dict,
                max_distance: float = DEFAULT_PART_MAX_DISTANCE) -> PartMatching:
    """Empareja las partes de dos reportes M3, clase por clase, con el método húngaro.

    Argumentos:
        report_a / report_b: Reportes M3 de las imágenes de antes y después.
        max_distance: Distancia máxima entre centros de caja normalizados.
    """
    parts_a, parts_b = report_a["partes"], report_b["partes"]
    classes = sorted({p["clase_parte"] for p in parts_a} | {p["clase_parte"] for p in parts_b})

    pares: List[PartMatch] = []
    for clase in classes:
        in_a = [p for p in parts_a if p["clase_parte"] == clase]
        in_b = [p for p in parts_b if p["clase_parte"] == clase]
        centers_a = [box_center(p["bbox"], report_a["width"], report_a["height"]) for p in in_a]
        centers_b = [box_center(p["bbox"], report_b["width"], report_b["height"]) for p in in_b]
        for i, j, distance in match_points(centers_a, centers_b, max_distance):
            pares.append(PartMatch(clase, in_a[i]["id"], in_b[j]["id"], round(distance, 4)))

    matched_a = {m.parte_id_a for m in pares}
    matched_b = {m.parte_id_b for m in pares}
    return PartMatching(
        pares=pares,
        solo_a=[p["id"] for p in parts_a if p["id"] not in matched_a],
        solo_b=[p["id"] for p in parts_b if p["id"] not in matched_b],
    )
