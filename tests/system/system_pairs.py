"""Pairs and paths used by the system tests (imported by ``conftest.py`` and the tests)."""

from __future__ import annotations

import os

from src.pipeline.orchestrator import PROJECT_ROOT

BATCH_IMAGES = os.path.join(PROJECT_ROOT, "data", "raw", "own-data", "batch_final", "images")

# Pairs chosen from the measured results (docs/resultados_sistema/RESULTADOS_SISTEMA_F1_040.md, section 9):
# p38 has two new damages found by the system; p15 has none and the system reports none.
PAIR_WITH_NEW = "p38_b3-accent-left-front-door"
PAIR_CLEAN = "p15_b2-gris-left-back"


def pair_paths(name: str):
    return (os.path.join(BATCH_IMAGES, f"{name}_A.jpg"), os.path.join(BATCH_IMAGES, f"{name}_B.jpg"))
