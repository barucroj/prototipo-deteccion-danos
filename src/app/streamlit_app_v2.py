"""Interfaz web de tres páginas: inicio (análisis de un par A/B), guía de uso y ajustes.

Todas muestran el mismo encabezado (número de TT, autor y título) y el pie legal.

    ./venv_cuda/Scripts/python.exe -m streamlit run src/app/streamlit_app_v2.py

Mismo pipeline que :mod:`src.app.streamlit_app` (M1 -> M2 -> M3 -> M4 con
:class:`src.pipeline.orchestrator.PairPipeline`, modelos cargados una vez por
proceso). Los ajustes viven en ``st.session_state`` para sobrevivir al cambio
de página.
"""

import html
import json
import os
import sys
import tempfile
from dataclasses import replace
from datetime import date

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.app.guide import example_preview, guide_page, states_legend, steps  # noqa: E402
from src.app.legal import legal_footer  # noqa: E402
from src.app.view import (comparison_rows, damage_label, damage_rows, is_table, orientation_label,  # noqa: E402
                          part_rows, report_fields, report_label, report_table, thumbnail, to_display,
                          uploads_key)
from src.detection_common.visualize import draw_detections, put_label  # noqa: E402
from src.m1_preprocessing.pipeline import APP_CONFIG  # noqa: E402
from src.m1_preprocessing.validation import ImageValidationError, full_hd_problem  # noqa: E402
from src.m3_damage.assignment.analyze import DEFAULT_DAMAGE_THRESHOLD, DEFAULT_PART_THRESHOLD  # noqa: E402
from src.m3_damage.assignment.merge import DEFAULT_MERGE_CONTAINMENT, DEFAULT_MERGE_IOU, MergeSettings  # noqa: E402
from src.m4_comparison.damages import (DEFAULT_DAMAGE_MAX_DISTANCE, DEFAULT_HYSTERESIS_THRESHOLD,  # noqa: E402
                                       NO_VISIBLE, NUEVO, PREEXISTENTE)
from src.m4_comparison.parts import DEFAULT_PART_MAX_DISTANCE  # noqa: E402
from src.m4_comparison.render import STATE_COLORS, _dashed_box  # noqa: E402
from src.m4_comparison.report import CHANGE_MAP_FILE, REPORT_FILE  # noqa: E402
from src.m4_comparison.view_check import DEFAULT_MIN_VIEW_OVERLAP, DEFAULT_MIN_VIEW_POINTS  # noqa: E402
from src.pipeline.orchestrator import (DEFAULT_DAMAGE_CHECKPOINT, DEFAULT_PARTS_CHECKPOINT,  # noqa: E402
                                       PairPipeline, PipelineSettings)

#: Clases de partes de car_parts/v4_mix_m1v2 (las mismas 10 de v3_mix) -> etiqueta para el usuario.
PART_LABELS = {"bumper": "Defensa", "door": "Puerta", "fender": "Salpicadera", "glass": "Cristal",
               "grille": "Parrilla", "hood": "Cofre", "light": "Faro / calavera", "mirror": "Espejo",
               "trunk": "Cajuela", "wheel": "Rueda"}
STATE_ORDER = [NUEVO, PREEXISTENTE, NO_VISIBLE]
STATE_NAMES = {NUEVO: "Nuevos", PREEXISTENTE: "Preexistentes", NO_VISIBLE: "No visibles"}
STATE_SINGULAR = {NUEVO: "Nuevo", PREEXISTENTE: "Preexistente", NO_VISIBLE: "No visible"}
FILL_ALPHA = {NUEVO: 0.5, PREEXISTENTE: 0.3, NO_VISIBLE: 0.0}

#: Cada ajuste con su valor por defecto; las claves son las de session_state de los widgets.
DEFAULTS = {
    "cfg_full_hd_quality": True,
    "cfg_white_balance": True,
    "cfg_auto_gamma": True,
    "cfg_denoise": True,
    "cfg_match_pair": True,
    "cfg_flat_background": True,
    "cfg_clahe": True,
    "cfg_part_threshold": float(DEFAULT_PART_THRESHOLD),
    "cfg_damage_threshold": float(DEFAULT_DAMAGE_THRESHOLD),
    "cfg_min_overlap": 0.50,
    "cfg_merge": True,
    "cfg_merge_iou": float(DEFAULT_MERGE_IOU),
    "cfg_merge_containment": float(DEFAULT_MERGE_CONTAINMENT),
    "cfg_preexisting_enabled": True,
    "cfg_preexisting_threshold": float(DEFAULT_HYSTERESIS_THRESHOLD),
    "cfg_part_distance": float(DEFAULT_PART_MAX_DISTANCE),
    "cfg_damage_distance": float(DEFAULT_DAMAGE_MAX_DISTANCE),
    "cfg_view_points": int(DEFAULT_MIN_VIEW_POINTS),
    "cfg_view_overlap": float(DEFAULT_MIN_VIEW_OVERLAP),
    "cfg_show_states": [NUEVO],
}

CSS = """
<style>
/* ---------- tokens ---------- */
:root {
  --bg: #F5F5F2; --surface: #FFFFFF; --subtle: #EEEEEA; --line: #E3E3DF;
  --ink: #24272D; --muted: #70747A; --accent: #642C4C; --accent-2: #874B69; --accent-soft: #F4EEF1;
  --viewport: #1E2024;
  --mono: 'Cascadia Mono', 'JetBrains Mono', Consolas, ui-monospace, monospace;
  --radius: 10px; --tt-h: 5.1rem; --nav-h: 3.25rem;
}
.stApp { background: var(--bg); color: var(--ink); }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; }
[data-testid="stStatusWidget"] { display: none; }
.stApp p, .stApp li, .stApp label, .stApp span, .stApp small { color: inherit; }
.stMarkdown, [data-testid="stWidgetLabel"] { color: var(--ink); }

/* ---------- page frame ---------- */
.block-container, [data-testid="stMainBlockContainer"] { max-width: 1360px;
  padding: calc(var(--tt-h) + var(--nav-h) + 2.2rem) 2.5rem 1.5rem 2.5rem !important; }

/* ---------- header: identity band (fixed) + Streamlit navigation below it ---------- */
[data-testid="stElementContainer"]:has(.tt-header) { position: fixed; top: 0; left: 0; right: 0;
  width: 100% !important; z-index: 1000000; margin: 0; }
.tt-header { box-sizing: border-box; height: var(--tt-h); background: var(--accent); color: #FFFFFF;
  padding: 0 3rem; display: flex; justify-content: space-between; align-items: center; gap: 2rem; }
.tt-header .tt-id { display: flex; align-items: center; gap: 0.9rem; min-width: 0; }
.tt-header .tt-mark { flex: none; font-family: var(--mono); font-size: 0.85rem; font-weight: 600;
  letter-spacing: 0.06em; color: #FFFFFF; border: 1px solid rgba(255, 255, 255, 0.45); border-radius: 4px;
  padding: 0.35rem 0.55rem; }
.tt-header .tt-eyebrow { font-size: 0.74rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: rgba(255, 255, 255, 0.72); line-height: 1.2; }
.tt-header .tt-eyebrow b { color: #FFFFFF; font-weight: 600; font-family: var(--mono); letter-spacing: 0.04em; }
.tt-header .tt-title { color: #FFFFFF; font-weight: 600; font-size: 1.1rem; line-height: 1.3; margin-top: 0.2rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tt-header .tt-metas { flex: none; display: flex; align-items: center; gap: 1.6rem; }
.tt-header .tt-meta { flex: none; text-align: right; line-height: 1.3; }
.tt-header .tt-meta + .tt-meta { border-left: 1px solid rgba(255, 255, 255, 0.3); padding-left: 1.6rem; }
.tt-header .tt-meta .tt-label { display: block; font-size: 0.66rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: rgba(255, 255, 255, 0.72); }
.tt-header .tt-meta .tt-author { font-size: 0.95rem; color: #FFFFFF; font-weight: 500; }
[data-testid="stHeader"] { top: var(--tt-h); height: var(--nav-h); min-height: var(--nav-h); background: var(--surface);
  border-bottom: 1px solid var(--line); box-shadow: none; padding-left: 1.75rem; }
[data-testid="stTopNavLink"] { font-size: 0.9rem; font-weight: 500; color: var(--muted); border-radius: 6px;
  padding: 0.3rem 0.75rem; }
[data-testid="stTopNavLink"]:hover { color: var(--accent); background: var(--accent-soft); }
[data-testid="stTopNavLink"][aria-current="page"] { color: var(--accent); background: var(--accent-soft); }
[data-testid="stTopNavLink"][aria-current="page"] span { color: var(--accent); font-weight: 600; }
@media (max-width: 900px) {
  :root { --tt-h: 5.4rem; }
  .tt-header { padding: 0 1rem; gap: 1rem; }
  .tt-header .tt-title { white-space: normal; font-size: 0.8rem;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
  .tt-header .tt-mark, .tt-header .tt-meta .tt-label { display: none; }
  .tt-header .tt-meta .tt-author { font-size: 0.76rem; }
  .block-container, [data-testid="stMainBlockContainer"] { padding-left: 1rem !important;
    padding-right: 1rem !important; }
}
@media (max-width: 1100px) { .tt-header .tt-metas { flex-direction: column; align-items: flex-end; gap: 0.15rem; }
  .tt-header .tt-meta + .tt-meta { border-left: none; padding-left: 0; }
  .tt-header .tt-meta .tt-label { display: none; } }
@media (max-width: 560px) { .tt-header .tt-metas { display: none; } }

/* ---------- typography ---------- */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); letter-spacing: -0.015em; }
.stApp h1 { font-size: 2.25rem; font-weight: 650; line-height: 1.15; padding: 0 0 0.35rem 0; }
.stApp h3 { font-size: 1.15rem; font-weight: 600; padding-top: 0.6rem; }
.eyebrow { font-family: var(--mono); font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--accent); margin-bottom: 0.2rem; }
.subtitle { color: var(--muted); font-size: 0.98rem; line-height: 1.55; max-width: 62rem; margin: -0.2rem 0 1.3rem 0; }
.section-head { display: flex; align-items: baseline; gap: 0.75rem; margin: 2.2rem 0 0.35rem 0;
  padding-top: 1.4rem; border-top: 1px solid var(--line); }
.section-head .section-num { font-family: var(--mono); font-size: 0.78rem; color: var(--accent); font-weight: 600; }
.section-head .section-title { font-size: 1.3rem; font-weight: 600; color: var(--ink); letter-spacing: -0.01em; }
[data-testid="stImageCaption"], [data-testid="stImageCaption"] *, [data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * { color: var(--muted) !important; opacity: 1 !important; }
[data-testid="stImageCaption"] { font-family: var(--mono); font-size: 0.74rem; letter-spacing: 0.01em;
  text-align: left; padding-top: 0.35rem; }

/* ---------- home: introduction ---------- */
.intro-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 2.5rem; margin: 0.9rem 0 1.1rem 0; }
.intro-item { border-left: 2px solid var(--line); padding-left: 1.1rem; }
.intro-item .intro-label { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted);
  font-weight: 600; margin-bottom: 0.4rem; }
.intro-item p { color: var(--ink); font-size: 0.96rem; line-height: 1.65; margin: 0; }
.intro-item b { color: var(--accent); font-weight: 600; }
.flow { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem; margin: 0.2rem 0 0.4rem 0; }
.flow span { font-size: 0.8rem; color: var(--ink); background: var(--surface); border: 1px solid var(--line);
  border-radius: 6px; padding: 0.28rem 0.65rem; }
.flow i { font-style: normal; color: var(--muted); font-size: 0.85rem; }
@media (max-width: 900px) { .intro-grid { grid-template-columns: 1fr; gap: 1.2rem; } }

/* ---------- surfaces ---------- */
[class*="st-key-card_"] { background: var(--surface); border-color: var(--line) !important; border-radius: var(--radius); }
[class*="st-key-card_"] h3 { padding-top: 0; font-size: 1.05rem; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
[data-testid="stAlertContainer"] { border-radius: 8px; }
.effect { color: var(--muted); font-size: 0.86rem; line-height: 1.55; margin: -0.2rem 0 1rem 0;
  border-left: 2px solid var(--subtle); padding-left: 0.75rem; }
.effect b { color: var(--ink); font-weight: 600; }
.chips { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.chips span { display: inline-block; border: 1px solid var(--line); background: var(--bg); border-radius: 6px;
  padding: 0.18rem 0.6rem; font-family: var(--mono); font-size: 0.72rem; color: var(--muted); }

/* ---------- upload module ---------- */
.st-key-card_upload { padding: 1.4rem 1.5rem 1.1rem 1.5rem; }
.slot-head { display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.55rem; }
.slot-head .slot-tag { flex: none; width: 2rem; height: 2rem; border-radius: 6px; display: inline-flex;
  align-items: center; justify-content: center; font-weight: 700; font-size: 0.95rem; color: #FFFFFF;
  background: var(--ink); }
.slot-head.b .slot-tag { background: var(--accent); }
.slot-head .slot-title { font-weight: 600; font-size: 1rem; color: var(--ink); line-height: 1.2; }
.slot-head .slot-sub { font-size: 0.8rem; color: var(--muted); line-height: 1.3; }
.st-key-upload_a [data-testid="stWidgetLabel"], .st-key-upload_b [data-testid="stWidgetLabel"] {
  position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
[data-testid="stFileUploaderDropzone"] { background: var(--bg); border: 1px dashed #CFCFCA; border-radius: 8px;
  padding: 1.1rem 1.1rem; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent-2); background: var(--accent-soft); }
[data-testid="stFileUploaderDropzone"] button { border-radius: 6px; }
[data-testid="stFileUploaderFile"] { background: var(--bg); border: 1px solid var(--line); border-radius: 8px;
  padding: 0.35rem 0.6rem; }
[data-testid="stFileUploaderFileName"] { font-family: var(--mono); font-size: 0.8rem; }
.st-key-slot_a [data-testid="stImageContainer"], .st-key-slot_b [data-testid="stImageContainer"],
.st-key-slot_a [data-testid="stImage"], .st-key-slot_b [data-testid="stImage"] { width: 100% !important; }
.st-key-slot_a [data-testid="stImage"] img, .st-key-slot_b [data-testid="stImage"] img {
  width: 100% !important; height: 15rem; object-fit: contain; background: var(--subtle); border-radius: 8px;
  border: 1px solid var(--line); }
.st-key-action_bar { border-top: 1px solid var(--line); padding-top: 1rem; margin-top: 0.4rem; }
/* The file uploader texts are fixed in English by Streamlit; they are replaced here. */
[data-testid="stFileUploaderDropzoneInstructions"] > div > :first-child { font-size: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > :first-child::after { content: "Arrastra la foto aquí";
  font-size: 0.92rem; color: var(--ink); font-weight: 500; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > :last-child { font-size: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > :last-child::after { content: "Máximo 200 MB por archivo · JPG, JPEG o PNG";
  font-size: 0.76rem; color: var(--muted); }
[data-testid="stFileUploaderDropzone"] button { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button::after { content: "Seleccionar archivo"; font-size: 0.86rem; }
[data-testid="stFileUploaderFileErrorMessage"] { font-size: 0 !important; }
[data-testid="stFileUploaderFileErrorMessage"]::after { content: "Archivo no admitido: usa JPG, JPEG o PNG de hasta 200 MB.";
  font-size: 0.8rem; }

/* ---------- buttons ---------- */
[data-testid="stBaseButton-primary"] { background: var(--accent); border-color: var(--accent); color: #FFFFFF;
  font-weight: 600; letter-spacing: 0.01em; min-height: 2.75rem; box-shadow: none; }
[data-testid="stBaseButton-primary"]:hover { background: var(--accent-2); border-color: var(--accent-2); color: #FFFFFF; }
[data-testid="stBaseButton-primary"]:disabled { background: var(--subtle); border-color: var(--line); color: #A3A6AB; }
[data-testid="stBaseButton-secondary"] { border-color: var(--line); background: var(--surface); color: var(--ink);
  font-weight: 500; }
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent-2); color: var(--accent); }
[data-testid="stDownloadButton"] button { border: 1px solid var(--line); background: var(--surface); color: var(--ink);
  font-weight: 500; font-size: 0.86rem; border-radius: 999px; min-height: 2.35rem; }
[data-testid="stDownloadButton"] button:hover { border-color: var(--accent); color: var(--accent);
  background: var(--accent-soft); }

/* ---------- processing ---------- */
[data-testid="stSpinner"] { background: var(--surface); border: 1px solid var(--line); border-left: 3px solid var(--accent);
  border-radius: 8px; padding: 0.85rem 1.1rem; margin: 0.6rem 0; }
[data-testid="stSpinner"] i { border-top-color: var(--accent) !important; }
[data-testid="stSpinner"] p { font-weight: 500; color: var(--ink); }

/* ---------- results ---------- */
.verdict { border-radius: var(--radius); padding: 1rem 1.25rem; margin: 1.6rem 0 1rem 0; border: 1px solid var(--line);
  background: var(--surface); font-size: 0.95rem; color: var(--muted); line-height: 1.55; }
.verdict::before { content: "Resultado de la inspección"; display: block; font-family: var(--mono); font-size: 0.68rem;
  letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin-bottom: 0.25rem; }
.verdict b { font-size: 1.2rem; color: var(--ink); font-weight: 650; }
.verdict.new { border-left: 5px solid #c62828; }
.verdict.new b { color: #c62828; }
.verdict.clean { border-left: 5px solid #2e7d32; }
.verdict.warn { border-left: 5px solid #b26a00; }
.stTabs [data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 0.55rem 0.9rem; font-weight: 500; }
.stTabs [data-baseweb="tab"] p { font-size: 0.92rem; }
.stTabs [aria-selected="true"] p { color: var(--accent); font-weight: 600; }
/* Image viewports: every result image sits in a dark frame of the same height, whole and undistorted.
   Not while an image is enlarged (Streamlit then locks the page scroll). */
/* Columns 1 : 1 : 2 with frames 3:4, 3:4 and 3:2 give the three frames the same height at any width. */
body:not([style*="overflow: hidden"]) .st-key-result_view [data-testid="stImage"] img {
  width: 100% !important; height: auto; aspect-ratio: 3 / 4; max-height: 72vh; object-fit: contain;
  background: var(--viewport); border-radius: 8px; }
body:not([style*="overflow: hidden"]) .st-key-result_view [data-testid="stColumn"]:nth-child(3) [data-testid="stImage"] img {
  aspect-ratio: 3 / 2; }
body:not([style*="overflow: hidden"]) [class*="st-key-only_view"] [data-testid="stImage"] img {
  width: 100% !important; height: clamp(220px, 46vh, 520px); object-fit: contain; background: var(--viewport);
  border-radius: 8px; }
.st-key-result_view [data-testid="stDownloadButton"] { margin-bottom: 0.2rem; }
.viewport-empty { aspect-ratio: 3 / 2; max-height: 72vh; border: 1px dashed #CFCFCA; border-radius: 8px;
  display: flex; align-items: center; justify-content: center; text-align: center; padding: 1.5rem;
  color: var(--muted); font-size: 0.88rem; background: var(--subtle); margin-top: 2.55rem; }
.legend { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 1.4rem; padding: 0.7rem 1rem;
  background: var(--surface); border: 1px solid var(--line); border-radius: 8px; margin: 0.9rem 0 0.8rem 0;
  font-size: 0.84rem; color: var(--ink); }
.legend .legend-title { font-family: var(--mono); font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--muted); }
.legend .item { display: inline-flex; align-items: center; gap: 0.45rem; }
.legend .item small { color: var(--muted); }
.legend .sw { width: 1.05rem; height: 0.75rem; border-radius: 2px; border: 2px solid; box-sizing: border-box; }
.legend .sw.dashed { border-style: dashed; background: transparent !important; }
.legend .shown { margin-left: auto; color: var(--muted); font-size: 0.8rem; }
.table-label { font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted);
  font-weight: 600; margin: 0.4rem 0 0.35rem 0; }
[data-testid^="stPageLink"] p, [data-testid^="stPageLink"] span { color: var(--accent) !important; font-weight: 500; }
/* ---------- settings: one row per setting (name and explanation | value and control) ---------- */
.st-key-cfg_status { align-items: flex-end; padding-bottom: 1.3rem; }
.st-key-cfg_status [data-testid="stCaptionContainer"] { text-align: right; }
.st-key-cfg_status [data-testid="stCaptionContainer"] p { font-size: 0.8rem; }
.st-key-cfg_status button { min-height: 2.1rem; font-size: 0.84rem; }
[class*="st-key-card_cfg_"] { padding: 0.9rem 1.4rem 0.4rem 1.4rem; gap: 0; }
[class*="st-key-card_cfg_"] h3 { font-size: 0.74rem !important; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--accent) !important; font-weight: 600; padding: 0 0 0.55rem 0; }
[class*="st-key-card_cfg_"] [data-testid="stHorizontalBlock"] { border-top: 1px solid var(--line); padding: 0.85rem 0; }
.param-name { font-weight: 600; font-size: 0.93rem; color: var(--ink); margin-bottom: 0.2rem; }
[class*="st-key-card_cfg_"] .effect { font-size: 0.8rem; line-height: 1.5; margin: 0; border: none; padding: 0;
  max-width: 44rem; }
.param-value { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
  margin-bottom: -0.35rem; }
.param-value span { font-size: 0.78rem; color: var(--muted); }
.param-value b { font-family: var(--mono); font-size: 1.3rem; font-weight: 600; color: var(--accent);
  font-variant-numeric: tabular-nums; }
.param-value.off b { color: #B9BBBF; }
[class*="st-key-card_cfg_"] [data-testid="stSliderThumbValue"] { display: none; }
[class*="st-key-card_cfg_"] [data-testid="stSliderTickBar"] { font-family: var(--mono); font-size: 0.7rem; }
[class*="st-key-card_cfg_"] [data-testid="stSlider"] { padding: 0 0.4rem; }
[class*="st-key-card_cfg_"] [data-testid="stCheckbox"] label p { font-size: 0.86rem; }
/* Two related sliders side by side: value over slider in each column. */
[class*="st-key-cfg_pair_"] { display: grid; grid-template-rows: auto auto; grid-auto-flow: column;
  grid-auto-columns: minmax(0, 1fr); column-gap: 1.5rem; row-gap: 0; }
@media (max-width: 640px) { [class*="st-key-cfg_pair_"] { grid-auto-flow: row; } }
/* Every image element takes the width of its column (an image otherwise shrinks to its own width). */
[data-testid="stElementContainer"]:has([data-testid="stImage"]),
[data-testid="stFullScreenFrame"]:has([data-testid="stImage"]),
[data-testid="stFullScreenFrame"]:has([data-testid="stImage"]) > div,
[data-testid="stImage"], [data-testid="stImageContainer"] { width: 100% !important; }
.st-key-cfg_optics { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.35rem 1rem; }
@media (max-width: 640px) { .st-key-cfg_optics { grid-template-columns: 1fr; } }
/* Display states: each option carries the color it is drawn with. */
.st-key-cfg_show_states button { padding: 0.45rem 1rem; }
.st-key-cfg_show_states button::before { content: ""; display: inline-block; width: 0.7rem; height: 0.7rem;
  border-radius: 2px; margin-right: 0.5rem; box-sizing: border-box; }
.st-key-cfg_show_states button:nth-of-type(1)::before { background: #e62828; }
.st-key-cfg_show_states button:nth-of-type(2)::before { background: #ffbe0066; border: 2px solid #ffbe00; }
.st-key-cfg_show_states button:nth-of-type(3)::before { border: 2px dashed #2896e6; }

/* Ordered view of the JSON report. */
[class*="st-key-card_report_"] { padding: 1.1rem 1.25rem; }
.report-title { font-weight: 600; font-size: 1.02rem; color: var(--ink); margin-bottom: 0.4rem; }
.report-label { margin-top: 1.6rem; }
.kv { display: grid; grid-template-columns: minmax(9rem, max-content) minmax(0, 1fr); gap: 0.3rem 1.25rem;
  margin: 0.2rem 0 0.6rem 0; font-size: 0.85rem; }
.kv dt { color: var(--muted); }
.kv dd { margin: 0; font-family: var(--mono); font-size: 0.8rem; color: var(--ink); overflow-wrap: anywhere; }
.kv-head { font-size: 0.7rem; letter-spacing: 0.1em; text-transform: uppercase; color: var(--accent); font-weight: 600;
  border-top: 1px solid var(--line); padding-top: 0.6rem; margin: 0.7rem 0 0.4rem 0; }
.st-key-example_view [data-testid="stImage"] img { width: 100% !important; height: 11rem; object-fit: contain;
  background: var(--subtle); border-radius: 8px; border: 1px solid var(--line); }
</style>
"""


# ---------------------------------------------------------------- estado de ajustes

def init_settings() -> None:
    """Valores por defecto en la primera ejecución; luego reasigna cada clave para que Streamlit la conserve al cambiar de página."""
    for key, value in DEFAULTS.items():
        st.session_state[key] = st.session_state.get(key, value)


def reset_settings() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def current_settings() -> PipelineSettings:
    s = st.session_state
    return PipelineSettings(
        preprocess=replace(APP_CONFIG, require_full_hd=s.cfg_full_hd_quality, white_balance=s.cfg_white_balance,
                           auto_gamma=s.cfg_auto_gamma, denoise_dark=s.cfg_denoise, match_pair=s.cfg_match_pair,
                           flat_background=s.cfg_flat_background, clahe=s.cfg_clahe),
        validate=True,
        part_threshold=s.cfg_part_threshold, damage_threshold=s.cfg_damage_threshold,
        min_overlap=s.cfg_min_overlap,
        merge=MergeSettings(s.cfg_merge, s.cfg_merge_iou, s.cfg_merge_containment),
        part_max_distance=s.cfg_part_distance, damage_max_distance=s.cfg_damage_distance,
        hysteresis_threshold=s.cfg_preexisting_threshold if s.cfg_preexisting_enabled else None,
        min_view_points=int(s.cfg_view_points), min_view_overlap=s.cfg_view_overlap)


def changed_settings() -> list:
    return [key for key, value in DEFAULTS.items() if st.session_state[key] != value]


@st.cache_resource(show_spinner="Cargando los modelos (partes y daños)...")
def get_pipeline() -> PairPipeline:
    return PairPipeline.from_checkpoints(DEFAULT_PARTS_CHECKPOINT, DEFAULT_DAMAGE_CHECKPOINT)


# ---------------------------------------------------------------- dibujo

def shown_damages(comparison: dict, states) -> list:
    """Daños del reporte M4 en los estados elegidos, en orden de despliegue (nuevos primero); numerados 1..N."""
    order = [s for s in STATE_ORDER if s in states]
    return sorted((d for d in comparison["danos"] if d["estado"] in order), key=lambda d: order.index(d["estado"]))


def draw_damages_on_b(image_b: np.ndarray, comparison: dict, result_b, states) -> np.ndarray:
    """Imagen B con los daños de ``states``: máscara, caja (punteada si no es visible) y número para la tabla."""
    canvas = image_b.copy()
    analyses = [result_b.analysis] + ([result_b.support] if result_b.support is not None else [])
    masks = {d["id"]: m for a in analyses for d, m in zip(a.report["danos"], a.damages.masks)}
    scale = max(0.5, max(canvas.shape[:2]) / 1600)
    line = max(3, int(round(scale * 4)))
    shown = shown_damages(comparison, states)
    for d in shown:
        mask = masks.get(d["id_b"]) if d["id_b"] else None
        if mask is not None:
            alpha = FILL_ALPHA[d["estado"]]
            canvas[mask] = ((1 - alpha) * canvas[mask] + alpha * np.array(STATE_COLORS[d["estado"]])).astype(np.uint8)
    for number, d in enumerate(shown, 1):
        color = STATE_COLORS[d["estado"]]
        x1, y1, x2, y2 = (int(v) for v in d["bbox_en_b"])
        if d["estado"] == NO_VISIBLE:
            _dashed_box(canvas, (x1, y1, x2, y2), color, line)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line if d["estado"] == NUEVO else max(2, line // 2))
        put_label(canvas, f" {number} ", (x1, y1 - 8 * scale), scale * 1.8, color)
    return canvas


def draw_only(result, what: str) -> np.ndarray:
    detections = result.analysis.parts if what == "parts" else result.analysis.damages
    names = [PART_LABELS.get(n, n) if what == "parts" else n for n in detections.names]
    names = [n.encode("ascii", "ignore").decode() for n in names]  # Las fuentes de OpenCV solo admiten ASCII
    return draw_detections(result.image.copy(), detections.boxes, list(range(len(detections))),
                           detections.scores, dict(enumerate(names)), masks=detections.masks)


def png(image_bgr: np.ndarray) -> bytes:
    return cv2.imencode(".png", image_bgr)[1].tobytes()


def part_name(name):
    return PART_LABELS.get(name, name) if name else "Sin parte asignada"


# ---------------------------------------------------------------- página: ajustes

def effect(text: str) -> None:
    st.markdown(f'<div class="effect">{text}</div>', unsafe_allow_html=True)


def param_row(name: str, text: str, ratio=(5, 4)):
    """Un ajuste: nombre y explicación a la izquierda; devuelve la columna derecha para sus controles."""
    left, right = st.columns(list(ratio), gap="large", vertical_alignment="center")
    left.markdown(f'<div class="param-name">{name}</div><div class="effect">{text}</div>', unsafe_allow_html=True)
    return right


def value_head(container, key: str, label: str = "", disabled: bool = False) -> None:
    """Valor actual de un slider, en grande arriba de él (se oculta la etiqueta propia del slider)."""
    value = st.session_state[key]
    shown = f"{value:.2f}" if isinstance(value, float) else str(value)
    container.markdown(f'<div class="param-value{" off" if disabled else ""}"><span>{label}</span>'
                       f'<b>{shown}</b></div>', unsafe_allow_html=True)


def value_slider(container, label: str, low, high, step, key: str, disabled: bool = False,
                 caption: str = "") -> None:
    value_head(container, key, caption, disabled)
    container.slider(label, low, high, step=step, key=key, disabled=disabled, label_visibility="collapsed")


def settings_page() -> None:
    changed = changed_settings()
    head = st.columns([3, 1], vertical_alignment="bottom")
    with head[0]:
        st.markdown('<div class="eyebrow">Configuración</div>', unsafe_allow_html=True)
        st.title("Ajustes del análisis")
        st.markdown('<div class="subtitle">Los valores predeterminados son los que se usaron en la evaluación. '
                    'Cada ajuste explica qué pasa si se sube o se baja.</div>', unsafe_allow_html=True)
    with head[1].container(key="cfg_status"):
        st.caption(f"{len(changed)} ajuste(s) distinto(s) al predeterminado." if changed
                   else "Todos los ajustes están en su valor predeterminado.")
        st.button("Restaurar predeterminados", on_click=reset_settings, width="stretch", disabled=not changed)

    with st.container(border=True, key="card_cfg_show"):
        st.subheader("Qué mostrar sobre la imagen B")
        right = param_row(
            "Daños dibujados en el resultado",
            "Solo cambia lo que se dibuja y se lista en la pestaña «Resultado»; el análisis es el mismo. "
            "<b>Nuevos</b> (rojo): aparecen en B y no estaban en A. <b>Preexistentes</b> (naranja): ya estaban en "
            "A. <b>No visibles</b> (azul, contorno punteado): estaban en A y no se ven en B; se dibujan en su "
            "posición estimada y conviene revisarlos.")
        right.segmented_control("Daños dibujados en el resultado", STATE_ORDER, selection_mode="multi",
                                format_func=STATE_NAMES.get, key="cfg_show_states", label_visibility="collapsed")

    with st.container(border=True, key="card_cfg_damage"):
        st.subheader("Detección de daños")
        right = param_row(
            "Confianza mínima de un daño",
            "Un daño se reporta solo si el detector está al menos así de seguro. <b>Subirlo</b> quita "
            "detecciones falsas (reflejos, suciedad) pero deja fuera daños poco evidentes. <b>Bajarlo</b> "
            "encuentra más daños reales, a cambio de más falsos. Con 0.30 la evaluación dio cerca de un nuevo "
            "falso por par; con 0.75 (predeterminado), uno cada cuatro o cinco pares.")
        value_slider(right, "Confianza mínima de un daño", 0.05, 0.95, 0.05, "cfg_damage_threshold")
        right = param_row(
            "Confianza mínima de un daño preexistente",
            "Antes de marcar un daño de B como <b>nuevo</b>, se busca en A (mismo tipo y misma "
            "posición) aceptando detecciones con esta confianza más baja. Si se encuentra, es "
            "<b>preexistente</b>. <b>Bajarlo</b> reconoce más daños que ya estaban, con menos nuevos falsos, pero "
            "una detección muy débil en A puede ocultar un daño nuevo real. <b>Subirlo</b> hasta la confianza "
            "mínima de un daño equivale a apagarlo. En la evaluación, entre 0.20 y 0.35 dio el mejor resultado.")
        right.checkbox("Reconocer daños preexistentes con menor confianza en la foto A",
                       key="cfg_preexisting_enabled")
        value_slider(right, "Confianza mínima de un daño preexistente", 0.05, 0.95, 0.05,
                     "cfg_preexisting_threshold", disabled=not st.session_state.cfg_preexisting_enabled)
        if (st.session_state.cfg_preexisting_enabled
                and st.session_state.cfg_preexisting_threshold >= st.session_state.cfg_damage_threshold):
            right.info("Con este valor igual o mayor que la confianza mínima de un daño, no tiene efecto.")

    with st.container(border=True, key="card_cfg_parts"):
        st.subheader("Partes del vehículo")
        right = param_row(
            "Confianza mínima de una parte",
            "<b>Subirlo</b> deja solo partes seguras: algunos daños quedan \"sin parte asignada\". <b>Bajarlo</b> "
            "agrega partes dudosas que pueden recibir un daño por error. Entre 0.65 y 0.90 el resultado es "
            "prácticamente igual; 0.70 es el predeterminado.")
        value_slider(right, "Confianza mínima de una parte", 0.05, 0.95, 0.05, "cfg_part_threshold")
        right = param_row(
            "Fracción del daño que debe caer dentro de la parte",
            "Un daño se asigna a la parte que más lo cubre si la cubre al menos en esta fracción. "
            "<b>Subirlo</b> deja sin parte a los daños que están en la unión de dos piezas; <b>bajarlo</b> "
            "asigna parte incluso cuando el daño apenas la toca.")
        value_slider(right, "Fracción del daño que debe caer dentro de la parte", 0.05, 0.95, 0.05, "cfg_min_overlap")
        right = param_row(
            "Unir detecciones del mismo tipo que se enciman",
            "Evita contar dos veces el mismo rayón cuando el detector lo parte en dos. Valores <b>más bajos</b> "
            "unen más (pueden juntar dos daños distintos); <b>más altos</b> unen menos.")
        right.checkbox("Unir detecciones del mismo tipo que se enciman", key="cfg_merge")
        pair = right.container(key="cfg_pair_merge")
        value_slider(pair, "Solape mínimo para unir", 0.05, 0.95, 0.05, "cfg_merge_iou",
                     disabled=not st.session_state.cfg_merge, caption="Solape mínimo para unir")
        value_slider(pair, "Contención mínima para unir", 0.05, 1.0, 0.05, "cfg_merge_containment",
                     disabled=not st.session_state.cfg_merge, caption="Contención mínima para unir")

    with st.container(border=True, key="card_cfg_compare"):
        st.subheader("Comparación de A y B")
        right = param_row(
            "Distancia máxima entre partes y entre daños",
            "Qué tan lejos (como fracción de la imagen o de la parte) puede estar un daño de B de uno de A para "
            "considerarlos el mismo. <b>Subirlo</b> tolera fotos tomadas un poco movidas, pero puede emparejar "
            "dos daños distintos y ocultar uno nuevo. <b>Bajarlo</b> exige fotos casi idénticas; si no lo son, "
            "aparecen nuevos falsos. Estos valores aún no se calibraron con pares reales.")
        pair = right.container(key="cfg_pair_distance")
        value_slider(pair, "Distancia máxima entre partes", 0.05, 0.50, 0.05, "cfg_part_distance",
                     caption="Entre partes")
        value_slider(pair, "Distancia máxima entre daños", 0.05, 0.50, 0.05, "cfg_damage_distance",
                     caption="Entre daños")
        right = param_row(
            "Verificación de la misma vista",
            "Antes de comparar se verifica que A y B sean la misma vista del vehículo. <b>Bajarlos</b> bloquea "
            "menos pares: en fotos reales de coches lisos u oscuros hubo pares correctos con 7 a 30 puntos. "
            "Pero también aceptaría fotos de otra vista u otro coche, y la comparación no tendría sentido. "
            "Si un par queda bloqueado, en la página de análisis se puede comparar de todos modos.")
        pair = right.container(key="cfg_pair_view")
        value_slider(pair, "Puntos coincidentes mínimos", 5, 100, 5, "cfg_view_points",
                     caption="Puntos coincidentes mínimos")
        value_slider(pair, "Solape mínimo del vehículo", 0.10, 0.95, 0.05, "cfg_view_overlap",
                     caption="Solape mínimo del vehículo")

    with st.container(border=True, key="card_cfg_photos"):
        st.subheader("Preparación de las fotos")
        right = param_row(
            "Calidad Full HD",
            "Toda foto se lleva a Full HD: 1920 × 1080 si es horizontal y 1080 × 1920 si es vertical (lo decide "
            "su lado más largo), completa y con bandas grises si su proporción es distinta. <b>Encendido</b>: solo "
            "se aceptan fotos de al menos ese tamaño, que solo se reducen. <b>Apagado</b>: se aceptan fotos más "
            "pequeñas y se amplían, pero se rechaza la que necesite ampliarse ×2 o más, porque tres de cada cuatro "
            "píxeles serían inventados.")
        right.checkbox("Calidad Full HD (exigir al menos 1920 × 1080)", key="cfg_full_hd_quality")
        right = param_row(
            "Ajustes ópticos",
            "Se localiza el vehículo en cada foto y la foto se rechaza si no se encuentra uno. El balance de "
            "blancos, la gamma y la igualación de B con A reducen las diferencias de luz entre las dos fotos; el "
            "fondo gris evita detecciones fuera del vehículo. Si un ajuste empeora el resultado con tus fotos, apágalo.")
        optics = right.container(key="cfg_optics")
        optics.checkbox("Balance de blancos", key="cfg_white_balance")
        optics.checkbox("Aclarar fotos oscuras (gamma)", key="cfg_auto_gamma")
        optics.checkbox("Reducir ruido en fotos oscuras", key="cfg_denoise")
        optics.checkbox("Igualar los colores de B con los de A", key="cfg_match_pair")
        optics.checkbox("Fondo gris uniforme (quitar el fondo)", key="cfg_flat_background")
        optics.checkbox("Mejorar contraste del vehículo (CLAHE)", key="cfg_clahe")


# ---------------------------------------------------------------- página: análisis

def save_upload(upload, folder: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, os.path.basename(upload.name))
    with open(path, "wb") as handle:
        handle.write(upload.getbuffer())
    return path


def settings_chips(settings: PipelineSettings) -> None:
    chips = ["Calidad Full HD" if settings.preprocess.require_full_hd else "Full HD: ampliación menor a ×2",
             f"Daños ≥ {settings.damage_threshold:.2f}",
             (f"Preexistentes ≥ {settings.hysteresis_threshold:.2f}" if settings.hysteresis_threshold is not None
              else "Preexistentes: sin confianza reducida"),
             f"Partes ≥ {settings.part_threshold:.2f}",
             f"Vista: {settings.min_view_points} puntos, solape {settings.min_view_overlap:.2f}"]
    st.markdown('<div class="chips">' + "".join(f"<span>{c}</span>" for c in chips) + "</div>",
                unsafe_allow_html=True)


#: Claves de sesión del último resultado; siempre se asignan y se borran juntas.
RESULT_KEYS = ("pair", "pair_settings", "pair_uploads")


def discard_result() -> None:
    for key in RESULT_KEYS:
        st.session_state.pop(key, None)


def run_analysis(upload_a, upload_b, settings) -> None:
    pipeline = get_pipeline()
    with tempfile.TemporaryDirectory() as folder:
        path_a = save_upload(upload_a, os.path.join(folder, "A"))
        path_b = save_upload(upload_b, os.path.join(folder, "B"))
        try:
            with st.spinner("Analizando las dos fotos..."):
                pair = pipeline.analyze_pair(path_a, path_b, settings, name_a=upload_a.name, name_b=upload_b.name)
        except ImageValidationError as error:
            discard_result()
            st.error(str(error))
            return
    st.session_state["pair"] = pair
    st.session_state["pair_settings"] = settings
    st.session_state["pair_uploads"] = uploads_key(upload_a, upload_b)


def force_comparison() -> None:
    pair = st.session_state["pair"]
    pair.comparison, pair.change_map = get_pipeline().compare(pair.a, pair.b, st.session_state["pair_settings"],
                                                              force=True)


def verdict(pair) -> None:
    report = pair.comparison
    view = report["verificacion_vista"]
    if pair.change_map is None:
        st.markdown(f'<div class="verdict warn"><b>No se pudo comparar el par.</b><br>A y B no parecen la misma '
                    f'vista del vehículo ({view["puntos"]} puntos coincidentes, mínimo {view["umbral_puntos"]}; '
                    f'solape {view["solape"]:.2f}, mínimo {view["umbral_solape"]:.2f}). Revisa que las fotos '
                    f'correspondan o compara de todos modos.</div>', unsafe_allow_html=True)
        st.button("Comparar de todos modos", on_click=force_comparison, type="primary")
        return
    summary = report["resumen"]
    new = summary["nuevos"]
    others = (f'{summary["preexistentes"]} preexistente(s) y {summary["no_visibles"]} no visible(s) en B '
              f'(estaban en A y no se ven). Los daños se dibujan en la pestaña «Resultado».')
    if new:
        st.markdown(f'<div class="verdict new"><b>{new} daño(s) nuevo(s) en la devolución.</b><br>'
                    f'Además: {others}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="verdict clean"><b>Sin daños nuevos.</b><br>{others}</div>',
                    unsafe_allow_html=True)
    if report["comparacion_forzada"]:
        st.warning("Comparación forzada: la verificación indicó que A y B podrían no ser la misma vista. "
                   "Revisa todos los daños.")


def shown_rows(comparison: dict, states) -> list:
    return [{"#": i, "Estado": STATE_SINGULAR[d["estado"]], "Tipo": damage_label(d["tipo"]),
             "Parte": part_name(d["parte"]), "Confianza": round(d["confianza"], 2),
             "Revisar": "Sí" if d["requiere_revision"] else "No"}
            for i, d in enumerate(shown_damages(comparison, states), 1)]


def _hex(bgr) -> str:
    """Color CSS de un color BGR de OpenCV."""
    return "#{:02x}{:02x}{:02x}".format(*reversed(bgr))


def legend(shown: str) -> None:
    """Colores del mapa de cambios y de la imagen B marcada: los mismos STATE_COLORS con que se dibujan."""
    new, old, hidden = (_hex(STATE_COLORS[s]) for s in (NUEVO, PREEXISTENTE, NO_VISIBLE))
    st.markdown(f'<div class="legend"><span class="legend-title">Leyenda</span>'
                f'<span class="item"><span class="sw" style="background:{new};border-color:{new}"></span>'
                f'<b>Nuevo</b><small>rojo</small></span>'
                f'<span class="item"><span class="sw" style="background:{old}55;border-color:{old}"></span>'
                f'<b>Preexistente</b><small>naranja tenue</small></span>'
                f'<span class="item"><span class="sw dashed" style="border-color:{hidden}"></span>'
                f'<b>No visible</b><small>contorno punteado · posición estimada</small></span>'
                f'<span class="shown">Imagen B: se muestran {shown}</span></div>', unsafe_allow_html=True)


def result_tab(pair) -> None:
    """A, la B marcada y el mapa de cambios completo lado a lado, cada uno con su descarga arriba."""
    states = st.session_state.cfg_show_states or []
    with st.container(key="result_view"):
        cols = st.columns([1, 1, 2], gap="medium")
        cols[0].download_button("Descargar reporte JSON", json.dumps(pair.to_json(), indent=2, ensure_ascii=False),
                                file_name=REPORT_FILE, mime="application/json", width="stretch",
                                key="download_report_result")
        cols[0].image(to_display(pair.a.image), caption=f"Imagen A · {pair.a.analysis.report['archivo']}",
                      width="stretch")
        if pair.change_map is None:
            cols[1].image(to_display(pair.b.image), caption=f"Imagen B · {pair.b.analysis.report['archivo']}",
                          width="stretch")
            cols[2].markdown('<div class="viewport-empty">Sin mapa de cambios: A y B no se compararon.</div>',
                             unsafe_allow_html=True)
            return
        new_image = draw_damages_on_b(pair.b.image, pair.comparison, pair.b, states)
        shown = ", ".join(STATE_NAMES[s].lower() for s in STATE_ORDER if s in states) or "ningún estado"
        cols[1].download_button("Descargar imagen B marcada (PNG)", png(new_image), file_name="imagen_b_marcada.png",
                                mime="image/png", width="stretch")
        cols[1].image(to_display(new_image), caption=f"Imagen B · se muestran: {shown}", width="stretch")
        cols[2].download_button("Descargar mapa de cambios (PNG)", png(pair.change_map), file_name=CHANGE_MAP_FILE,
                                mime="image/png", width="stretch")
        cols[2].image(to_display(pair.change_map),
                      caption="Mapa de cambios completo (nuevos, preexistentes y no visibles)", width="stretch")
    legend(shown)
    rows = shown_rows(pair.comparison, states)
    if rows:
        st.markdown('<div class="table-label">Daños marcados en la imagen B</div>', unsafe_allow_html=True)
        st.dataframe(rows, hide_index=True, width="stretch")
    elif states:
        st.caption("No hay daños en los estados elegidos.")
    else:
        st.caption("No hay estados elegidos: cámbialo en «Ajustes» → «Qué mostrar sobre la imagen B».")


def only_tab(pair, what: str) -> None:
    cols = st.container(key=f"only_view_{what}").columns(2, gap="medium")
    for col, result, name in ((cols[0], pair.a, "Imagen A"), (cols[1], pair.b, "Imagen B")):
        report = result.analysis.report
        with col:
            st.image(to_display(draw_only(result, what)), caption=name, width="stretch")
            if what == "parts":
                rows = part_rows(report)
                for row in rows:
                    row["Parte"] = part_name(row["Parte"])
            else:
                rows = damage_rows(report)
                for row, dano in zip(rows, report["danos"]):
                    row["Parte"] = part_name(dano["parte"])
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch")
            else:
                st.caption("Nada detectado con los ajustes actuales.")


def report_block(data: dict) -> None:
    """Vista ordenada de un objeto del reporte: sus campos simples como lista clave-valor, luego cada
    objeto anidado bajo su propio encabezado y cada lista de registros como tabla."""
    fields = report_fields(data)
    if fields:
        st.markdown('<dl class="kv">' + "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>"
                                               for k, v in fields) + "</dl>", unsafe_allow_html=True)
    for key, value in data.items():
        if isinstance(value, dict):
            st.markdown(f'<div class="kv-head">{html.escape(report_label(key))}</div>', unsafe_allow_html=True)
            report_block(value)
        elif is_table(value):
            st.markdown(f'<div class="kv-head">{html.escape(report_label(key))} · {len(value)}</div>',
                        unsafe_allow_html=True)
            st.dataframe(report_table(value), hide_index=True, width="stretch")


def report_card(report: dict, key: str) -> None:
    with st.container(border=True, key=f"card_report_{key}"):
        st.markdown(f'<div class="report-title">{html.escape(report_label(key))}</div>', unsafe_allow_html=True)
        report_block(report[key])


def detail_tab(pair) -> None:
    """Detalle de cada daño y el reporte JSON completo, en una pestaña."""
    st.markdown('<div class="table-label">Detalle por daño</div>', unsafe_allow_html=True)
    rows = comparison_rows(pair.comparison)
    for row in rows:
        row["Parte"] = part_name(row["Parte"]) if row["Parte"] != "Sin parte asignada" else row["Parte"]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.caption("No se detectaron daños en ninguna de las dos fotos.")
    view = pair.comparison["verificacion_vista"]
    st.caption(f"Verificación de vista: {view['puntos']} puntos coincidentes (mínimo {view['umbral_puntos']}), "
               f"solape {view['solape']:.2f} (mínimo {view['umbral_solape']:.2f}).")

    report = pair.to_json()
    head = st.columns([3, 1], vertical_alignment="bottom")
    head[0].markdown('<div class="table-label report-label">Reporte JSON</div>', unsafe_allow_html=True)
    head[1].download_button("Descargar reporte JSON", json.dumps(report, indent=2, ensure_ascii=False),
                            file_name=REPORT_FILE, mime="application/json", width="stretch")
    ordered, raw = st.tabs(["Vista ordenada", "JSON completo"])
    with ordered:
        report_card(report, "m4")
        cols = st.columns(2, gap="medium")
        for col, key in zip(cols, ("A", "B")):
            with col:
                report_card(report, key)
    with raw, st.container(border=True, key="card_report_json"):
        st.json(report, expanded=2)


def empty_state() -> None:
    """Antes del primer resultado: los pasos y un ejemplo de lo que devuelve el análisis."""
    st.subheader("Cómo funciona")
    steps()
    st.subheader("Así se verá el resultado")
    cols = st.columns([3, 1], gap="large")
    with cols[0].container(key="example_view"):
        example_preview()
    with cols[1]:
        states_legend()
        if "guide" in PAGES:
            st.page_link(PAGES["guide"], label="Ver la guía completa", icon=":material/menu_book:")


def upload_preview(column, upload, strict: bool, max_upscale: float) -> None:
    """Miniatura de una foto subida con su tamaño y orientación, y un aviso si será rechazada."""
    if upload is None:
        return
    preview = thumbnail(upload.getvalue())
    if preview is None:
        column.warning("No se pudo leer la imagen: revisa que sea un JPG o PNG válido.")
        return
    image, (width, height) = preview
    column.image(image, caption=f"{upload.name} · {width} × {height} · {orientation_label(width, height)}",
                 width="stretch")
    problem = full_hd_problem(width, height, strict, max_upscale)
    if problem:
        column.warning(f"Esta foto será rechazada: {problem}")


#: Datos del Trabajo Terminal que se muestran en el encabezado de cada página.
TT_NUMBER = "2027-1-0005"
TT_AUTHOR = "Antonio Baruc Rojas Cuapio"
TT_TITLE = ("Prototipo de sistema automatizado de detección de daños vehiculares basado en redes neuronales "
            "y deep learning")

#: Introducción de la página de inicio: de qué trata el TT y para qué sirve esta interfaz.
INTRO = [
    f"Este prototipo forma parte del Trabajo Terminal {TT_NUMBER} de la Escuela Superior de Cómputo del "
    "Instituto Politécnico Nacional. Compara dos fotografías del mismo vehículo, una al entregarlo en renta "
    "(<b>A</b>) y otra al recibirlo (<b>B</b>), y señala los daños externos que aparecieron entre ambas.",
    "El análisis lo realizan dos redes neuronales <b>Mask R-CNN</b> con <b>ResNet-50</b> como red troncal, "
    "preentrenadas con Microsoft COCO y adaptadas por aprendizaje por transferencia. Una segmenta las partes del "
    "vehículo y la otra detecta los daños de la carrocería, como golpes, rayones y fisuras. Después, el "
    "prototipo asigna cada daño a su parte y compara A con B para clasificarlo como nuevo, preexistente o no "
    "visible.",
]


MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]


def today_label(day: date = None) -> str:
    """Fecha de hoy en español, como en el encabezado: «4 de diciembre de 2026»."""
    day = day or date.today()
    return f"{day.day} de {MONTHS[day.month - 1]} de {day.year}"


def tt_header() -> None:
    """Encabezado de cada página: título del TT, su número, su autor y la fecha de hoy."""
    st.markdown(f'<div class="tt-header"><div class="tt-id"><span class="tt-mark">TT</span><div>'
                f'<div class="tt-eyebrow">ESCOM · IPN · Trabajo Terminal <b>{TT_NUMBER}</b></div>'
                f'<div class="tt-title">{TT_TITLE}</div></div></div>'
                f'<div class="tt-metas"><div class="tt-meta"><span class="tt-label">Autor</span>'
                f'<span class="tt-author">{TT_AUTHOR}</span></div>'
                f'<div class="tt-meta"><span class="tt-label">Fecha</span>'
                f'<span class="tt-author">{today_label()}</span></div></div></div>', unsafe_allow_html=True)


#: Etiquetas de los dos párrafos de introducción y las etapas que describe el segundo.
INTRO_LABELS = ["Objetivo", "Redes neuronales"]
INTRO_FLOW = ["Segmentación de partes", "Detección de daños", "Asignación de cada daño a su parte",
              "Comparación A ↔ B", "Nuevo · preexistente · no visible"]


def section_head(number: str, title: str) -> None:
    st.markdown(f'<div class="section-head"><span class="section-num">{number}</span>'
                f'<span class="section-title">{title}</span></div>', unsafe_allow_html=True)


def slot_head(letter: str, title: str, subtitle: str) -> str:
    return (f'<div class="slot-head {letter.lower()}"><span class="slot-tag">{letter}</span><div>'
            f'<div class="slot-title">{title}</div><div class="slot-sub">{subtitle}</div></div></div>')


def analysis_page() -> None:
    st.markdown('<div class="eyebrow">Visión artificial · Mask R-CNN · ResNet-50</div>', unsafe_allow_html=True)
    st.title("Detección de daños vehiculares")
    st.markdown('<div class="intro-grid">' + "".join(
        f'<div class="intro-item"><div class="intro-label">{label}</div><p>{p}</p></div>'
        for label, p in zip(INTRO_LABELS, INTRO)) + "</div>", unsafe_allow_html=True)
    st.markdown('<div class="flow">' + "<i>→</i>".join(f"<span>{s}</span>" for s in INTRO_FLOW) + "</div>",
                unsafe_allow_html=True)
    section_head("01", "Analiza un par de fotos")
    st.markdown('<div class="subtitle">Sube la foto de la entrega (A) y la de la devolución (B), tomadas desde la '
                'misma posición. Se marcan los daños que aparecen en B y no estaban en A.</div>',
                unsafe_allow_html=True)

    settings = current_settings()
    with st.container(border=True, key="card_upload"):
        cols = st.columns(2, gap="large")
        slots = (cols[0].container(key="slot_a"), cols[1].container(key="slot_b"))
        slots[0].markdown(slot_head("A", "Imagen A", "Antes de la renta"), unsafe_allow_html=True)
        slots[1].markdown(slot_head("B", "Imagen B", "Después de la renta"), unsafe_allow_html=True)
        upload_a = slots[0].file_uploader("Foto A · antes (entrega)", type=["jpg", "jpeg", "png"], key="upload_a")
        upload_b = slots[1].file_uploader("Foto B · después (devolución)", type=["jpg", "jpeg", "png"],
                                          key="upload_b")
        for column, upload in ((slots[0], upload_a), (slots[1], upload_b)):
            upload_preview(column, upload, settings.preprocess.require_full_hd, settings.preprocess.max_upscale)
        bottom = st.container(key="action_bar").columns([3, 1], vertical_alignment="center")
        with bottom[0]:
            settings_chips(settings)
        if bottom[1].button("Analizar", type="primary", width="stretch", disabled=not (upload_a and upload_b)):
            run_analysis(upload_a, upload_b, settings)

    # D-4: un resultado solo se muestra junto a las fotos con que se calculó.
    if st.session_state.get("pair_uploads") != uploads_key(upload_a, upload_b):
        discard_result()
    pair = st.session_state.get("pair")
    if pair is None:
        empty_state()
        return
    section_head("02", "Resultado del análisis")
    if st.session_state.get("pair_settings") != settings:
        st.info("Los ajustes cambiaron desde el último análisis. Pulsa «Analizar» para aplicarlos.")

    verdict(pair)
    tabs = st.tabs(["Resultado", "Solo daños", "Solo partes", "Detalle y JSON"])
    with tabs[0]:
        result_tab(pair)
    with tabs[1]:
        only_tab(pair, "damages")
    with tabs[2]:
        only_tab(pair, "parts")
    with tabs[3]:
        detail_tab(pair)


# ---------------------------------------------------------------- app

#: Páginas de navegación por nombre; :func:`main` las crea en cada ejecución para enlazarlas entre sí.
PAGES = {}


def main() -> None:
    st.set_page_config(page_title="Detección de daños vehiculares", page_icon=":material/directions_car:",
                       layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_settings()
    PAGES["analysis"] = st.Page(analysis_page, title="Inicio", icon=":material/home:", default=True)
    PAGES["guide"] = st.Page(guide_page, title="Guía", icon=":material/menu_book:")
    PAGES["settings"] = st.Page(settings_page, title="Ajustes", icon=":material/tune:")
    page = st.navigation([PAGES["analysis"], PAGES["guide"], PAGES["settings"]], position="top")
    tt_header()
    page.run()
    legal_footer()


if __name__ == "__main__":
    main()
