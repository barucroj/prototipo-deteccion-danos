"""The 10 shots of an inspection session and their expected orientation (thesis module M1).

The web interface asks for the shots in a fixed order: 6 portrait and 4
landscape. Each shot has a photo A (delivery) and a photo B (return). The
interface already checks the upload; M1 checks it again on the server, so a
photo taken in the wrong orientation is rejected with a message for the user
instead of being squeezed into the wrong Full HD frame.

TODO(confirm): real name and orientation of each shot. For now shots 1-6 are
portrait and 7-10 landscape.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from src.m1_preprocessing.full_hd import orientation_of
from src.m1_preprocessing.validation import ImageValidationError

#: Shots in upload order: ``{"id", "nombre", "orientacion"}``.
SHOTS: List[Dict[str, str]] = (
    [{"id": f"toma_{i:02d}", "nombre": f"Toma {i}", "orientacion": "vertical"} for i in range(1, 7)]
    + [{"id": f"toma_{i:02d}", "nombre": f"Toma {i}", "orientacion": "horizontal"} for i in range(7, 11)]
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
