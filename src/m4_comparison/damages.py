"""Clasifica cada daño como nuevo, preexistente o no visible (módulo M4 de la tesis).

Determinista, sin red neuronal. Los daños del mismo tipo se emparejan entre A y
B con el método húngaro, en dos etapas:

1. **por parte**: dentro de cada parte emparejada por :mod:`src.m4_comparison.parts`,
   por la distancia entre sus ``pos_relativa`` (centroide normalizado a la caja
   de la parte), robusta a pequeños cambios de encuadre entre tomas;
2. **imagen**: lo que sobra (daños sin parte, en una parte vista en una sola
   imagen o asignados a partes distintas en cada imagen, p. ej. en una unión)
   por la distancia entre sus centros de caja normalizados a la imagen.

Luego:

* un daño de B emparejado con uno de A es **preexistente**;
* un daño de B sin pareja es **nuevo**;
* un daño de A sin pareja es **no_visible**: se marca para revisión, nunca se
  descarta (puede estar oculto, no detectado por M3 o reparado).

**Histéresis.** Un daño solo existe sobre el umbral de daño, pero su pareja en la
otra foto puede quedar un poco debajo (otra luz, reflejos). Opcionalmente, cada
lado recibe las detecciones de *soporte* del otro: las que están entre un umbral
bajo y el umbral de daño. Un daño sin pareja se busca de nuevo entre ellas, con
las mismas dos etapas; si aparece, es **preexistente** (``histeresis``), no nuevo
ni no visible. Las detecciones de soporte nunca se vuelven daño por sí solas.

El umbral de distancia no está calibrado: aún no hay pares A/B con referencia.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from src.m4_comparison.matching import match_points
from src.m4_comparison.parts import (DEFAULT_PART_MAX_DISTANCE, PartMatching, box_center,
                                     match_parts)

#: Distancia máxima entre ``pos_relativa`` (etapa 1) o centros de caja normalizados
#: (etapa 2) del mismo daño en A y B.
DEFAULT_DAMAGE_MAX_DISTANCE = 0.15
#: Confianza mínima de una detección de soporte para la histéresis. Sin calibrar.
DEFAULT_HYSTERESIS_THRESHOLD = 0.3

NUEVO = "nuevo"
PREEXISTENTE = "preexistente"
NO_VISIBLE = "no_visible"

POR_PARTE = "parte"
POR_IMAGEN = "imagen"


@dataclass(frozen=True)
class DamageStatus:
    """Veredicto sobre un daño.

    ``id_a`` / ``id_b`` son los ids de daño de M3; uno es ``None`` en ``nuevo`` y
    ``no_visible``. ``distancia`` y ``metodo`` (``"parte"`` o ``"imagen"``) solo se
    llenan en ``preexistente``.
    """

    estado: str
    tipo: str
    id_a: Optional[str]
    id_b: Optional[str]
    parte: Optional[str]
    distancia: Optional[float] = None
    metodo: Optional[str] = None
    histeresis: bool = False


@dataclass
class Comparison:
    """Resultado de M4 para un par A/B."""

    partes: PartMatching
    danos: List[DamageStatus]

    def count(self, estado: str) -> int:
        return sum(1 for d in self.danos if d.estado == estado)


def _rel_pos(dano: dict):
    return dano["pos_relativa"]


def _match_same_type(damages_a: Sequence[dict], damages_b: Sequence[dict], position_a,
                     position_b, max_distance: float) -> List[Tuple[dict, dict, float]]:
    """Emparejamiento húngaro tipo por tipo; ``position_x(damage)`` da su punto."""
    pairs = []
    for tipo in sorted({d["tipo"] for d in damages_a} & {d["tipo"] for d in damages_b}):
        in_a = [d for d in damages_a if d["tipo"] == tipo]
        in_b = [d for d in damages_b if d["tipo"] == tipo]
        points_a = [position_a(d) for d in in_a]
        points_b = [position_b(d) for d in in_b]
        for i, j, distance in match_points(points_a, points_b, max_distance):
            pairs.append((in_a[i], in_b[j], distance))
    return pairs


def _match_two_stages(danos_a: Sequence[dict], danos_b: Sequence[dict], report_a: dict, report_b: dict,
                      part_matching: PartMatching, max_distance: float) -> Dict[str, Tuple[dict, float, str]]:
    """Empareja daños de A y B: por parte y luego lo que sobra por posición en la imagen.

    Devuelve:
        ``{id en B: (daño en A, distancia, método)}``.
    """
    matched: Dict[str, Tuple[dict, float, str]] = {}
    used_a = set()
    for part in part_matching.pares:
        in_a = [d for d in danos_a if d["parte_id"] == part.parte_id_a]
        in_b = [d for d in danos_b if d["parte_id"] == part.parte_id_b]
        for dano_a, dano_b, distance in _match_same_type(
                in_a, in_b, _rel_pos, _rel_pos, max_distance):
            matched[dano_b["id"]] = (dano_a, distance, POR_PARTE)
            used_a.add(dano_a["id"])

    left_a = [d for d in danos_a if d["id"] not in used_a]
    left_b = [d for d in danos_b if d["id"] not in matched]
    # Cada lado se normaliza al tamaño de su propia imagen.
    for dano_a, dano_b, distance in _match_same_type(
            left_a, left_b,
            lambda d: box_center(d["bbox"], report_a["width"], report_a["height"]),
            lambda d: box_center(d["bbox"], report_b["width"], report_b["height"]),
            max_distance):
        matched[dano_b["id"]] = (dano_a, distance, POR_IMAGEN)
    return matched


def classify_damages(report_a: dict, report_b: dict, part_matching: PartMatching,
                     max_distance: float = DEFAULT_DAMAGE_MAX_DISTANCE,
                     support_a: Sequence[dict] = (), support_b: Sequence[dict] = ()) -> List[DamageStatus]:
    """Clasifica cada daño de A y B dadas las partes emparejadas.

    Argumentos:
        support_a / support_b: Detecciones de soporte de cada imagen para la
            histéresis (mismo formato que ``danos``, ids distintos); vacío = sin
            histéresis.

    Devuelve:
        Un :class:`DamageStatus` por daño de B (en el orden de B), luego uno por
        daño de A emparejado con una detección de soporte de B, luego uno por daño
        de A sin pareja (en el orden de A). Cada daño de ambos reportes aparece
        exactamente una vez; las detecciones de soporte, solo como parejas.
    """
    danos_a, danos_b = report_a["danos"], report_b["danos"]
    matched = _match_two_stages(danos_a, danos_b, report_a, report_b, part_matching, max_distance)
    used_a = {dano_a["id"] for dano_a, _, _ in matched.values()}

    left_b = [d for d in danos_b if d["id"] not in matched]
    rescued_b = _match_two_stages(support_a, left_b, report_a, report_b, part_matching, max_distance)         if support_a and left_b else {}
    left_a = [d for d in danos_a if d["id"] not in used_a]
    # Emparejado con A como lado "B": las claves son ids de A.
    rescued_a = _match_two_stages(support_b, left_a, report_b, report_a, part_matching.swapped(), max_distance)         if support_b and left_a else {}

    estados: List[DamageStatus] = []
    for dano in danos_b:
        if dano["id"] in matched or dano["id"] in rescued_b:
            dano_a, distance, method = matched.get(dano["id"]) or rescued_b[dano["id"]]
            estados.append(DamageStatus(PREEXISTENTE, dano["tipo"], dano_a["id"], dano["id"],
                                        dano["parte"], round(distance, 4), method,
                                        histeresis=dano["id"] not in matched))
        else:
            estados.append(DamageStatus(NUEVO, dano["tipo"], None, dano["id"], dano["parte"]))
    for dano in left_a:
        if dano["id"] in rescued_a:
            dano_b, distance, method = rescued_a[dano["id"]]
            estados.append(DamageStatus(PREEXISTENTE, dano["tipo"], dano["id"], dano_b["id"],
                                        dano_b["parte"], round(distance, 4), method, histeresis=True))
    for dano in left_a:
        if dano["id"] not in rescued_a:
            estados.append(DamageStatus(NO_VISIBLE, dano["tipo"], dano["id"], None, dano["parte"]))
    return estados


def compare_reports(report_a: dict, report_b: dict,
                    part_max_distance: float = DEFAULT_PART_MAX_DISTANCE,
                    damage_max_distance: float = DEFAULT_DAMAGE_MAX_DISTANCE,
                    support_a: Sequence[dict] = (), support_b: Sequence[dict] = ()) -> Comparison:
    """Corre M4 sobre los reportes M3 de las imágenes de antes (A) y después (B).

    ``support_a`` / ``support_b``: detecciones de soporte para la histéresis.
    """
    part_matching = match_parts(report_a, report_b, part_max_distance)
    danos = classify_damages(report_a, report_b, part_matching, damage_max_distance, support_a, support_b)
    return Comparison(partes=part_matching, danos=danos)


def add_hysteresis_arguments(parser) -> None:
    """``--hysteresis`` y ``--no-hysteresis`` para los CLI."""
    parser.add_argument("--hysteresis", type=float, default=DEFAULT_HYSTERESIS_THRESHOLD,
                        help="lowest confidence of a partner on the other photo (M4)")
    parser.add_argument("--no-hysteresis", action="store_true", help="look for partners only above the damage threshold")


def hysteresis_from_args(args) -> Optional[float]:
    return None if args.no_hysteresis else args.hysteresis
