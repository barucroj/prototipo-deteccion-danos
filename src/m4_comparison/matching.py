"""Emparejamiento húngaro con umbral de distancia, compartido por las etapas de partes y daños de M4.

Ambas etapas emparejan puntos de la imagen A con puntos de la B para que la
distancia total sea mínima y ningún par supere un umbral. El emparejamiento voraz
por vecino más cercano depende del orden y puede robar un punto a un par más
cercano; :func:`scipy.optimize.linear_sum_assignment` no.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_points(points_a: Sequence[Sequence[float]], points_b: Sequence[Sequence[float]],
                 max_distance: float) -> List[Tuple[int, int, float]]:
    """Empareja puntos de A y B minimizando la distancia euclidiana total.

    Argumentos:
        points_a / points_b: ``(x, y)`` por punto, en el mismo espacio normalizado.
        max_distance: Los pares más alejados que esto no se emparejan.

    Devuelve:
        ``(index_a, index_b, distance)`` por par emparejado, ordenado por
        ``index_a``. Los índices que no aparecen no tienen pareja.

    Los pares más allá de ``max_distance`` cuestan más que cualquier total válido,
    así el solver primero maximiza el número de pares válidos y luego minimiza su
    distancia; los inválidos se quitan al final.
    """
    if len(points_a) == 0 or len(points_b) == 0:
        return []

    a = np.asarray(points_a, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(points_b, dtype=np.float64).reshape(-1, 2)
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

    invalid = distances > max_distance
    forbidden = 1.0 + distances[~invalid].sum() if (~invalid).any() else 1.0
    cost = np.where(invalid, forbidden, distances)

    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c), float(distances[r, c]))
            for r, c in zip(rows, cols) if not invalid[r, c]]
