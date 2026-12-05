"""Validation of the only regular expression of the system: the name of a labeled pair photo.

``PAIR_FILE_PATTERN`` (src/evaluation/ground_truth.py) reads ``pNN_<vista>_A|B.<ext>``
and extracts the pair number, the view and the side. A wrong match would pair
the wrong photos or put a path where a name is expected.
"""

from __future__ import annotations

import pytest

from src.evaluation.ground_truth import PAIR_FILE_PATTERN


@pytest.mark.parametrize("name, par, vista, lado", [
    ("p01_duster-front_A.jpg", "p01", "duster-front", "A"),
    ("p01_duster-front_B.jpg", "p01", "duster-front", "B"),
    ("p53_b3-jeep-left_B.jpeg", "p53", "b3-jeep-left", "B"),
    ("p7_x_A.png", "p7", "x", "A"),
    ("p100_vista_B.jpg", "p100", "vista", "B"),
    ("P12_Jetta-Lado_b.JPG", "P12", "Jetta-Lado", "b"),  # case-insensitive
    ("p02_con_guion_bajo_A.jpg", "p02", "con_guion_bajo", "A"),  # the view may contain "_"
    ("p03_vista con espacio_B.png", "p03", "vista con espacio", "B"),
])
def test_valid_names_are_accepted_and_split(name, par, vista, lado):
    match = PAIR_FILE_PATTERN.match(name)
    assert match is not None
    assert match.groups() == (par, vista, lado)


@pytest.mark.parametrize("name, reason", [
    ("01_duster_A.jpg", "falta la p del número de par"),
    ("p_duster_A.jpg", "el par no tiene número"),
    ("pXX_duster_A.jpg", "el número de par no es numérico"),
    ("p01_A.jpg", "falta la vista"),
    ("p01__A.jpg", "vista vacía"),
    ("p01_duster_C.jpg", "lado distinto de A o B"),
    ("p01_duster_AB.jpg", "lado de dos letras"),
    ("p01_duster_A.gif", "extensión no admitida"),
    ("p01_duster_A.jpg.exe", "extensión doble"),
    ("p01_duster_A", "sin extensión"),
    ("p01_duster-A.jpg", "lado separado con guion"),
    (" p01_duster_A.jpg", "espacio al inicio"),
    ("p01_duster_A.jpg ", "espacio al final"),
    ("images/p01_duster_A.jpg", "ruta antes del nombre"),
])
def test_invalid_names_are_rejected(name, reason):
    assert PAIR_FILE_PATTERN.match(name) is None, reason


@pytest.mark.parametrize("name", [
    "p01_x/../../secreto_A.jpg",
    "p01_..\\..\\secreto_A.jpg",
    "p01_../fuera_B.png",
])
def test_names_with_path_separators_are_rejected(name):
    """The view is part of a file name: a "/" or "\\" would make the loader leave ``images/``."""
    assert PAIR_FILE_PATTERN.match(name) is None
