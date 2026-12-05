"""Integration tests: M1 -> M2 -> M3 -> M4 with the real models on a real pair.

The unit tests of each module use fake models or hand-written reports; these
check that the output of each real module is a valid input for the next one
(RNF07) and that the whole chain produces the report and change map (RF09).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2

from src.m4_comparison.damages import NO_VISIBLE, NUEVO, PREEXISTENTE
from src.m4_comparison.report import save_report
from src.pipeline.orchestrator import PROJECT_ROOT

from system_pairs import PAIR_WITH_NEW, pair_paths

PART_FIELDS = {"id", "clase_parte", "confianza", "bbox", "area_px"}
DAMAGE_FIELDS = {"id", "tipo", "confianza", "bbox", "area_px", "parte", "parte_id", "solapamiento", "pos_relativa"}


def test_m1_output_is_the_image_m2_m3_analyze(result_with_new):
    for side in (result_with_new.a, result_with_new.b):
        meta, report = side.metadata, side.analysis.report
        height, width = side.image.shape[:2]
        assert (meta["width"], meta["height"]) == (width, height)
        assert (report["width"], report["height"]) == (width, height)
        assert side.image.ndim == 3 and side.image.shape[2] == 3


def test_m2_parts_have_the_fields_m3_needs(result_with_new):
    partes = result_with_new.b.analysis.report["partes"]
    assert partes, "M2 no encontró partes en la foto B"
    for parte in partes:
        assert PART_FIELDS <= set(parte)
        assert parte["confianza"] >= result_with_new.b.analysis.report["umbral_partes"]
    assert len(result_with_new.b.analysis.parts.masks) == len(partes)


def test_m3_damages_are_assigned_to_m2_parts(result_with_new):
    report = result_with_new.b.analysis.report
    part_ids = {p["id"] for p in report["partes"]}
    assert report["danos"], "M3 no encontró daños en la foto B de un par con daños nuevos"
    for dano in report["danos"]:
        assert DAMAGE_FIELDS <= set(dano)
        if dano["parte_id"] is not None:
            assert dano["parte_id"] in part_ids
            assert dano["solapamiento"] >= report["umbral_solapamiento"]
            x, y = dano["pos_relativa"]
            assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0


def test_m4_classifies_every_m3_damage_exactly_once(result_with_new):
    comparison = result_with_new.comparison
    ids_b = [d["id_b"] for d in comparison["danos"] if d["id_b"] is not None and not d["histeresis"]]
    ids_a = [d["id_a"] for d in comparison["danos"] if d["id_a"] is not None and not d["histeresis"]]
    assert sorted(ids_b) == sorted(d["id"] for d in result_with_new.b.analysis.report["danos"])
    assert set(ids_a) <= {d["id"] for d in result_with_new.a.analysis.report["danos"]}
    assert {d["estado"] for d in comparison["danos"]} <= {NUEVO, PREEXISTENTE, NO_VISIBLE}
    resumen = comparison["resumen"]
    assert resumen["nuevos"] + resumen["preexistentes"] + resumen["no_visibles"] == len(comparison["danos"])


def test_report_and_change_map_are_written(result_with_new, tmp_path):
    save_report(result_with_new.comparison, result_with_new.change_map, str(tmp_path))
    with open(tmp_path / "reporte_par.json", encoding="utf-8") as handle:
        assert json.load(handle) == json.loads(json.dumps(result_with_new.comparison))
    change_map = cv2.imread(str(tmp_path / "mapa_cambios.png"))
    assert change_map.shape == result_with_new.b.image.shape
    json.dumps(result_with_new.to_json())


def test_command_line_runs_the_whole_chain(tmp_path):
    path_a, path_b = pair_paths(PAIR_WITH_NEW)
    completed = subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "scripts", "analyze_pair.py"),
                                path_a, path_b, "-o", str(tmp_path), "--force"],
                               cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert (tmp_path / "reporte_par.json").is_file()
    assert (tmp_path / "mapa_cambios.png").is_file()
