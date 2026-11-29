"""The 8 shots of an inspection session and their expected orientation (thesis module M1).

The web interface asks for the shots in a fixed order (phone camera):

* I1, I2, I3 (left side) and D1, D2, D3 (right side): portrait, at 1.5 m;
* F (front) and T (rear): landscape, at 2.5 m.

Each shot has a photo A (delivery) and a photo B (return). The
interface already checks the upload; M1 checks it again on the server, so a
photo taken in the wrong orientation is rejected with a message for the user
instead of being squeezed into the wrong Full HD frame.

The orientation of each shot follows the reference pairs of batch3: side
views are portrait, front and rear views landscape.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from src.m1_preprocessing.full_hd import orientation_of
from src.m1_preprocessing.validation import ImageValidationError

#: Shots in upload order: ``{"id", "nombre", "orientacion", "distancia_m"}``.
SHOTS: List[Dict] = (
    [{"id": f"I{i}", "nombre": f"Lateral izquierdo {i}", "orientacion": "vertical", "distancia_m": 1.5}
     for i in (1, 2, 3)]
    + [{"id": f"D{i}", "nombre": f"Lateral derecho {i}", "orientacion": "vertical", "distancia_m": 1.5}
       for i in (1, 2, 3)]
    + [{"id": "F", "nombre": "Frente", "orientacion": "horizontal", "distancia_m": 2.5},
       {"id": "T", "nombre": "Trasera", "orientacion": "horizontal", "distancia_m": 2.5}]
)

_NAMES = {"vertical": "vertical", "horizontal": "horizontal"}


def shot(shot_id: str, shots: Sequence[dict] = SHOTS) -> dict:
    for s in shots:
        if s["id"] == shot_id:
            return s
    raise ImageValidationError("sesion", f"La toma «{shot_id}» no pertenece a la sesión.")


def expected_orientation(shot_id: str, shots: Sequence[dict] = SHOTS) -> str:
    return shot(shot_id, shots)["orientacion"]


def check_orientation(image: np.ndarray, expected: str, label: str = "La foto") -> str:
    """Raise ``ImageValidationError("orientacion")`` if the upright image does not have ``expected`` orientation."""
    actual = orientation_of(image)
    if expected not in _NAMES:
        raise ValueError(f"orientación desconocida: {expected!r}")
    if actual != expected:
        raise ImageValidationError(
            "orientacion", f"{label} se tomó en {actual} y esta toma debe ser {expected}. Vuelve a tomarla.")
    return actual


def validate_session(shot_ids: Sequence[str], shots: Sequence[dict] = SHOTS) -> None:
    """The uploaded shots must be exactly the configured ones, in order.

    Raises:
        ImageValidationError: ``code="sesion"`` with the first problem found.
    """
    expected = [s["id"] for s in shots]
    ids = list(shot_ids)
    if len(ids) != len(expected):
        raise ImageValidationError(
            "sesion", f"Se esperaban {len(expected)} tomas y se recibieron {len(ids)}.")
    for position, (got, want) in enumerate(zip(ids, expected), start=1):
        if got != want:
            raise ImageValidationError(
                "sesion", f"La toma {position} debería ser «{want}» y se recibió «{got}».")
