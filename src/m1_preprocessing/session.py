"""The 8 shots of an inspection session (thesis module M1).

The web interface asks for the shots in a fixed order (phone camera):

* I1, I2, I3 (left side) and D1, D2, D3 (right side), at 1.5 m;
* F (front) and T (rear), at 2.5 m.

Each shot has a photo A (delivery) and a photo B (return). The interface
already checks the upload; M1 checks again on the server that the session is
complete and in order. The orientation is not imposed by the shot: M1 infers
it from each photo (:func:`src.m1_preprocessing.full_hd.orientation_from_size`).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from src.m1_preprocessing.validation import ImageValidationError

#: Shots in upload order: ``{"id", "nombre", "distancia_m"}``.
SHOTS: List[Dict] = (
    [{"id": f"I{i}", "nombre": f"Lateral izquierdo {i}", "distancia_m": 1.5} for i in (1, 2, 3)]
    + [{"id": f"D{i}", "nombre": f"Lateral derecho {i}", "distancia_m": 1.5} for i in (1, 2, 3)]
    + [{"id": "F", "nombre": "Frente", "distancia_m": 2.5},
       {"id": "T", "nombre": "Trasera", "distancia_m": 2.5}]
)


def shot(shot_id: str, shots: Sequence[dict] = SHOTS) -> dict:
    for s in shots:
        if s["id"] == shot_id:
            return s
    raise ImageValidationError("sesion", f"La toma «{shot_id}» no pertenece a la sesión.")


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
