"""Métricas del sistema completo (M1→M4) contra el IoU mínimo, con umbral de daños 0.75.

Reutiliza los reportes guardados de la corrida forzada de batch_final
(docs/resultados_sistema/corrida_final/pares/<pNN_vista>/: m3/A.json, m3/B.json, m4/reporte_par.json),
así que no vuelve a correr los modelos: solo cambia el IoU con el que un daño real
cuenta como detectado. Escribe en docs/resultados_sistema/ la tabla CSV y en figuras/ las PNG.

    ./venv_cuda/Scripts/python.exe docs/resultados_sistema/iou_vs_metricas_sistema.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.ground_truth import load_batch  # noqa: E402
from src.evaluation.metrics import evaluate_pair, summarize  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BATCH = os.path.join(ROOT, "data", "raw", "own-data", "batch_final")
EVAL = os.path.join(ROOT, "docs", "resultados_sistema", "corrida_final", "pares")
OUT = os.path.join(ROOT, "docs", "resultados_sistema")
IOUS = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
MAIN_IOU = 0.3

# Paleta categórica (orden fijo) y tintas de texto.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#1f2328", "#6b6b6b", "#e6e6e6"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def collect():
    truths = load_batch(BATCH)
    reports = {t.par: [load(os.path.join(EVAL, f"{t.par}_{t.vista}", n))
                       for n in ("m3/A.json", "m3/B.json", "m4/reporte_par.json")] for t in truths}
    rows = []
    for iou in IOUS:
        s = summarize([evaluate_pair(t, *reports[t.par], min_iou=iou) for t in truths])
        n, p = s["nuevo"], s["por_par"]
        rows.append({"iou": iou, "precision": n["precision"], "recall": n["recall"], "f1": n["f1"],
                     "tp": n["tp"], "fp": n["fp"], "fn": n["fn"], "falsos_por_par": n["falsos_por_par"],
                     "accuracy_par": p["accuracy"], "pares_exactos": p["exactos"],
                     "pares_exactos_ratio": p["exactos_ratio"], "recall_deteccion": s["deteccion"]["recall"],
                     "detectados": s["deteccion"]["detectados"], "reales": s["deteccion"]["reales"],
                     "tipo_correcto": s["tipos"]["accuracy"]})
    return rows, len(truths)


def style(ax, title, ylabel, ylim=None):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel("IoU mínimo para contar un daño como detectado", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2)
    ax.set_xticks(np.arange(0.1, 0.951, 0.1))
    ax.set_xlim(0.03, 0.97)
    if ylim:
        ax.set_ylim(*ylim)
    ax.axvline(MAIN_IOU, color="#9c9c9c", linestyle="--", linewidth=1, zorder=0)
    ax.text(MAIN_IOU + 0.01, ax.get_ylim()[1], " IoU principal (0.3)", color=TEXT2, fontsize=8, va="top")


def lines(ax, rows, series):
    x = [r["iou"] for r in rows]
    for key, label, color in series:
        y = [np.nan if r[key] is None else r[key] for r in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=4, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=len(series), labelcolor=TEXT)


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(OUT, "figuras", name)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("escrito", path)


def main():
    rows, n_pairs = collect()
    with open(os.path.join(OUT, "iou_vs_metricas_sistema.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sub = f"batch_final ({n_pairs} pares), umbral de daños 0.75, forzado, histéresis 0.3"
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    lines(ax, rows, [("precision", "Precision", BLUE), ("recall", "Recall", ORANGE), ("f1", "F1", AQUA)])
    style(ax, f"Daños nuevos: Precision, Recall y F1 contra el IoU\n{sub}", "Valor", (0, 1))
    save(fig, "iou_vs_prf_nuevos.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    lines(ax, rows, [("tp", "Aciertos (TP)", AQUA), ("fp", "Nuevos falsos (FP)", ORANGE),
                     ("fn", "Nuevos perdidos (FN)", BLUE)])
    style(ax, f"Daños nuevos: aciertos y errores contra el IoU ({rows[0]['tp'] + rows[0]['fn']} nuevos reales)\n{sub}",
          "Número de daños", (0, max(r["fn"] for r in rows) + 3))
    save(fig, "iou_vs_errores_nuevos.png")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    lines(ax, rows, [("accuracy_par", "Accuracy por par", BLUE), ("pares_exactos_ratio", "Pares exactos", ORANGE),
                     ("recall_deteccion", "Recall de detección", AQUA), ("tipo_correcto", "Tipo correcto", YELLOW)])
    style(ax, f"Por par y por detección contra el IoU\n{sub}", "Proporción", (0, 1.05))
    save(fig, "iou_vs_pares_deteccion.png")

    for r in rows:
        print(f"IoU {r['iou']:.2f}  P {r['precision'] or 0:.3f}  R {r['recall']:.3f}  F1 {r['f1'] or 0:.3f}  "
              f"TP {r['tp']}  FP {r['fp']}  FN {r['fn']}  acc_par {r['accuracy_par']:.3f}  "
              f"exactos {r['pares_exactos']}  det {r['detectados']}/{r['reales']}")


if __name__ == "__main__":
    main()
