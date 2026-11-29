"""Acceptance tests: one or more per requirement of the technical document (RF01-RF11, RNF01-RNF05).

They run the real system as a user would (a pair of photos in, a report out)
and check what each requirement promises. The quality of the detection
(precision, recall, F1 on 53 labeled pairs) is not re-measured here: it is the
batch evaluation documented in docs/pruebas.
"""

from __future__ import annotations

import os
import socket
import time

import pytest
from PIL import Image

from src.m1_preprocessing.validation import ImageValidationError
from src.m4_comparison.damages import NUEVO
from src.pipeline.orchestrator import PROJECT_ROOT

from system_pairs import PAIR_CLEAN, PAIR_WITH_NEW, pair_paths

DAMAGE_TYPES = {"dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"}
PART_CLASSES = {"bumper", "door", "fender", "glass", "grille", "hood", "light", "mirror", "trunk", "wheel"}


# --------------------------------------------------------------- RF01 / RF02

def test_rf01_accepts_a_jpg_and_png_pair(pipeline, official_settings, tmp_path):
    path_a, path_b = pair_paths(PAIR_CLEAN)
    png_b = tmp_path / "despues.png"
    Image.open(path_b).save(png_b)
    result = pipeline.analyze_pair(path_a, str(png_b), official_settings, force=True)
    assert result.a.metadata["formato"] == "JPG"
    assert result.b.metadata["formato"] == "PNG"


@pytest.mark.parametrize("make, code", [
    (lambda p: Image.new("RGB", (1200, 700)).save(p, "JPEG"), "resolucion"),
    (lambda p: p.write_bytes(b"esto no es una foto"), "ilegible"),
    (lambda p: Image.new("RGB", (1200, 900)).save(p, "BMP"), "formato"),
])
def test_rf02_invalid_photo_is_reported_to_the_user(pipeline, official_settings, tmp_path, make, code):
    bad = tmp_path / "foto.jpg"
    make(bad)
    good, _ = pair_paths(PAIR_CLEAN)
    with pytest.raises(ImageValidationError) as error:
        pipeline.analyze_pair(good, str(bad), official_settings)
    assert error.value.code == code
    assert "foto.jpg" in str(error.value)  # the message names the file, in Spanish


# --------------------------------------------------------------------- RF03

def test_rf03_exif_orientation_is_corrected_and_optical_steps_are_off(pipeline, official_settings, tmp_path):
    path_a, _ = pair_paths(PAIR_CLEAN)
    rotated = tmp_path / "rotada.jpg"
    image = Image.open(path_a)
    exif = image.getexif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to display"
    image.save(rotated, "JPEG", exif=exif.tobytes())
    result = pipeline.analyze_image(str(rotated), "A", official_settings)
    meta = result.metadata
    steps = [t["nombre"] for t in meta["transformaciones"]]
    assert "orientacion_exif" in steps
    assert (meta["width"], meta["height"]) == (meta["height_original"], meta["width_original"])
    assert "reflejos_especulares" not in steps and "clahe" not in steps


# --------------------------------------------------------------- RF04 - RF07

def test_rf04_parts_are_segmented_with_class_and_confidence(result_with_new):
    partes = result_with_new.b.analysis.report["partes"]
    assert partes
    assert {p["clase_parte"] for p in partes} <= PART_CLASSES
    assert all(0.0 <= p["confianza"] <= 1.0 for p in partes)
    assert len(result_with_new.b.analysis.parts.masks) == len(partes)


def test_rf05_damages_are_detected_with_type_mask_and_confidence(result_with_new):
    danos = result_with_new.b.analysis.report["danos"]
    assert danos
    assert {d["tipo"] for d in danos} <= DAMAGE_TYPES
    assert all(0.0 <= d["confianza"] <= 1.0 and d["area_px"] > 0 for d in danos)
    assert len(result_with_new.b.analysis.damages.masks) == len(danos)


def test_rf06_rf07_damages_have_a_part_and_a_relative_position(result_with_new):
    assigned = [d for d in result_with_new.b.analysis.report["danos"] if d["parte"] is not None]
    assert assigned, "ningún daño de p38 quedó asignado a una parte"
    for dano in assigned:
        assert dano["parte"] in PART_CLASSES
        assert all(0.0 <= v <= 1.0 for v in dano["pos_relativa"])


# --------------------------------------------------------------- RF08 / RF09

def test_rf08_new_damage_is_reported_as_new(result_with_new):
    assert result_with_new.comparison["resumen"]["nuevos"] >= 1


def test_rf08_pair_without_changes_reports_no_new_damage(result_clean):
    assert result_clean.comparison["resumen"]["nuevos"] == 0


def test_rf09_report_has_type_part_location_confidence_and_state(result_with_new):
    comparison = result_with_new.comparison
    assert comparison["mapa_cambios"] == "mapa_cambios.png"
    assert result_with_new.change_map is not None
    for dano in comparison["danos"]:
        assert {"tipo", "parte", "bbox_en_b", "pos_relativa", "confianza", "estado"} <= set(dano)
    assert any(d["estado"] == NUEVO for d in comparison["danos"])


# --------------------------------------------------------------------- RF10

def test_rf10_web_interface_starts_without_errors():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(os.path.join(PROJECT_ROOT, "src", "app", "streamlit_app_v2.py"), default_timeout=60)
    app.run()
    assert not app.exception


# --------------------------------------------------------------------- RF11

def test_rf11_different_views_are_blocked_and_can_be_forced(pipeline, official_settings):
    path_a, _ = pair_paths(PAIR_WITH_NEW)
    _, path_b = pair_paths(PAIR_CLEAN)
    blocked = pipeline.analyze_pair(path_a, path_b, official_settings)
    assert blocked.comparison["verificacion_vista"]["comparable"] is False
    assert blocked.comparison["danos"] == [] and blocked.change_map is None

    forced = pipeline.compare(blocked.a, blocked.b, official_settings, force=True)[0]
    assert forced["comparacion_forzada"] is True
    assert all(d["requiere_revision"] for d in forced["danos"])


# ------------------------------------------------------------- RNF01 - RNF05

def test_rnf01_analysis_runs_without_network(pipeline, official_settings, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("el sistema intentó conectarse a la red")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    result = pipeline.analyze_pair(*pair_paths(PAIR_CLEAN), official_settings, force=True)
    assert result.comparison is not None


def test_rnf03_one_pair_takes_well_under_the_time_budget(pipeline, official_settings):
    # RNF03: a whole inspection (several pairs) in under 5 minutes. One pair here,
    # with the models already loaded; the stress test measures many pairs.
    start = time.perf_counter()
    pipeline.analyze_pair(*pair_paths(PAIR_WITH_NEW), official_settings, force=True)
    assert time.perf_counter() - start < 30


def test_rnf04_models_are_loaded_once_and_reused(pipeline, official_settings, monkeypatch):
    import src.detection_common.predict as predict

    def no_reload(*args, **kwargs):
        raise AssertionError("se volvió a cargar un modelo")
    monkeypatch.setattr(predict, "load_checkpoint", no_reload)
    parts_model, damage_model = pipeline.parts_model, pipeline.damage_model
    for name in (PAIR_WITH_NEW, PAIR_CLEAN):
        pipeline.analyze_pair(*pair_paths(name), official_settings, force=True)
    assert pipeline.parts_model is parts_model and pipeline.damage_model is damage_model


def test_rnf05_results_record_models_thresholds_and_transformations(result_with_new, official_settings):
    comparison = result_with_new.comparison
    assert comparison["modelos"]["partes"].endswith(os.path.join("v3_mix", "best_model.pth"))
    assert comparison["modelos"]["danos"].endswith(os.path.join("v2", "best_model.pth"))
    assert comparison["umbral_distancia"] == official_settings.damage_max_distance
    assert comparison["umbral_distancia_partes"] == official_settings.part_max_distance
    report_b = result_with_new.b.analysis.report
    assert report_b["umbral_danos"] == official_settings.damage_threshold
    assert report_b["umbral_partes"] == official_settings.part_threshold
    assert "transformaciones" in result_with_new.b.metadata
