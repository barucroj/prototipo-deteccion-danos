"""Web interface state, run with Streamlit's AppTest (no models are loaded)."""

import os

from streamlit.testing.v1 import AppTest

from src.pipeline.orchestrator import PROJECT_ROOT

APP = os.path.join(PROJECT_ROOT, "src", "app", "streamlit_app_v2.py")


def test_d4_previous_result_is_not_shown_when_the_photos_change():
    # D-4: a result was computed for some photos, then the user removed them or
    # loaded files the uploader rejects. The old result must disappear.
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state["pair"] = object()
    app.session_state["pair_settings"] = None
    app.session_state["pair_uploads"] = ("foto-a", "foto-b")
    app.run()
    assert not app.exception
    for key in ("pair", "pair_settings", "pair_uploads"):
        assert key not in app.session_state
    assert not any("daño(s) nuevo(s)" in m.value or "Sin daños nuevos" in m.value for m in app.markdown)


def test_empty_analysis_page_shows_the_steps_and_an_example():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    assert [s.value for s in app.subheader] == ["Cómo funciona", "Así se verá el resultado"]
    assert any("Pulsa «Analizar»" in m.value for m in app.markdown)


def _guide():
    from src.app.guide import guide_page

    guide_page()


def test_guide_page_renders_with_its_example_images():
    from src.app.guide import EXAMPLE

    assert all(os.path.isfile(path) for path in EXAMPLE.values())
    app = AppTest.from_function(_guide, default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Cómo usar"
    text = " ".join(m.value for m in app.markdown)
    assert "Ver únicamente los daños" in text and "Ver únicamente las partes del vehículo" in text


def test_every_page_has_the_tt_header_and_the_legal_footer():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Detección de daños vehiculares"
    text = " ".join(m.value for m in app.markdown)
    assert "2027-1-0005" in text and "Antonio Baruc Rojas Cuapio" in text
    assert [e.proto.popover.label for e in app.get("popover")] == ["Marco legal", "Términos y condiciones", "Aviso de privacidad"]
