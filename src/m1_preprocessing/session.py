"""Las 8 tomas de una sesión de inspección (módulo M1 de la tesis).

La interfaz web pide las tomas en orden fijo (cámara del teléfono):

* I1, I2, I3 (lado izquierdo) y D1, D2, D3 (lado derecho), a 1.5 m;
* F (frente) y T (trasera), a 2.5 m.

Cada toma tiene una foto A (entrega) y una foto B (devolución). La interfaz ya
revisa la carga; M1 vuelve a verificar en el servidor que la sesión esté completa
y en orden. La toma no impone la orientación: M1 la deduce de cada foto
(:func:`src.m1_preprocessing.full_hd.orientation_from_size`).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from src.m1_preprocessing.validation import ImageValidationError

#: Tomas en orden de carga: ``{"id", "nombre", "distancia_m"}``.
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
    """Las tomas subidas deben ser exactamente las configuradas, en orden.

    Lanza:
        ImageValidationError: ``code="sesion"`` con el primer problema encontrado.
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
