"""Corre el sistema completo (M1→M4) sobre batch_final y guarda las salidas separadas por módulo.

    ./venv_cuda/Scripts/python.exe docs/resultados_sistema/corrida_final/correr_final_batch.py

Configuración final: v3_mix + damage/v2, partes 0.7, daños 0.75, histéresis 0.3,
fusión de daños activada, comparación forzada (la verificación de vista se registra
pero no bloquea). Por par escribe en pares/<pNN_vista>/:

    m2/  A_partes.json, B_partes.json   partes detectadas (clase, confianza, bbox, área, máscara)
         A_partes.jpg, B_partes.jpg     todas las partes dibujadas
         masks/A_p-NN.png               una máscara por parte
    m3/  A.json, B.json                 reporte de M3 (daños con parte, solapamiento, pos_relativa)
         A_anotada.jpg, B_anotada.jpg   daños con su parte
         A_danos.jpg, B_danos.jpg       todos los daños del detector
         masks/A_B-NN.png               una máscara por daño
    m4/  reporte_par.json, mapa_cambios.png
    par.json                            metadatos de M1, tiempos y verificación de vista

y en evaluacion/ las métricas contra el ground truth (IoU 0.3 principal y 0.5).
"""
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from src.evaluation.ground_truth import load_batch  # noqa: E402
from src.evaluation.metrics import evaluate_pair, summarize  # noqa: E402
from src.evaluation.report import save_evaluation  # noqa: E402
from src.evaluation.run import evaluation_config  # noqa: E402
from src.m3_damage.assignment.output import save_analysis  # noqa: E402
from src.pipeline.orchestrator import PairPipeline, PipelineSettings  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_folder import draw_all  # noqa: E402

BATCH = os.path.join(ROOT, "data", "raw", "own-data", "batch_final")
OUT = os.path.dirname(os.path.abspath(__file__))
IOUS = [0.3, 0.5]
FORCE = True
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]


def save_parts(result, folder, stem):
    os.makedirs(os.path.join(folder, "masks"), exist_ok=True)
    report = result.analysis.report
    parts = []
    for entry, mask in zip(report["partes"], result.analysis.parts.masks):
        relative = f"masks/{stem}_{entry['id']}.png"
        cv2.imwrite(os.path.join(folder, relative), mask.astype(np.uint8) * 255)
        parts.append({**entry, "mascara": relative})
    data = {"imagen": stem, "archivo": report.get("archivo"), "width": report["width"],
            "height": report["height"], "umbral_partes": report["umbral_partes"], "partes": parts}
    with open(os.path.join(folder, f"{stem}_partes.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    cv2.imwrite(os.path.join(folder, f"{stem}_partes.jpg"), draw_all(result.image, result.analysis.parts), JPEG)


def save_pair(pair, folder):
    for stem, result in (("A", pair.a), ("B", pair.b)):
        save_parts(result, os.path.join(folder, "m2"), stem)
        m3 = os.path.join(folder, "m3")
        save_analysis(result.analysis, result.image, m3, stem)
        cv2.imwrite(os.path.join(m3, f"{stem}_danos.jpg"), draw_all(result.image, result.analysis.damages), JPEG)
    m4 = os.path.join(folder, "m4")
    os.makedirs(m4, exist_ok=True)
    with open(os.path.join(m4, "reporte_par.json"), "w", encoding="utf-8") as f:
        json.dump(pair.comparison, f, indent=2, ensure_ascii=False)
    if pair.change_map is not None:
        cv2.imwrite(os.path.join(m4, "mapa_cambios.png"), pair.change_map)
    record = pair.to_json()
    info = {"A": {"m1": record["A"]["m1"], "segundos": record["A"]["segundos"]},
            "B": {"m1": record["B"]["m1"], "segundos": record["B"]["segundos"]},
            "verificacion_vista": pair.comparison.get("verificacion_vista"),
            "comparacion_forzada": pair.comparison.get("comparacion_forzada")}
    with open(os.path.join(folder, "par.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False, default=str)


def main():
    truths = load_batch(BATCH)
    settings = PipelineSettings()
    pipeline = PairPipeline.from_checkpoints()
    results = {iou: [] for iou in IOUS}
    start = time.time()
    for i, truth in enumerate(truths, 1):
        name_a, name_b = os.path.basename(truth.path_a), os.path.basename(truth.path_b)
        pair = pipeline.analyze_pair(truth.path_a, truth.path_b, settings, name_a=name_a, name_b=name_b,
                                     force=FORCE)
        save_pair(pair, os.path.join(OUT, "pares", f"{truth.par}_{truth.vista}"))
        for iou in IOUS:
            results[iou].append(evaluate_pair(truth, pair.a.analysis.report, pair.b.analysis.report,
                                              pair.comparison, iou))
        s = pair.comparison["resumen"] if pair.comparison.get("resumen") else {}
        print(f"[{i}/{len(truths)}] {truth.par} {truth.vista}: {s}  ({time.time() - start:.0f} s)", flush=True)

    config = evaluation_config(BATCH, None, settings, pipeline.checkpoints, FORCE)
    summaries = {iou: summarize(results[iou]) for iou in IOUS}
    save_evaluation(os.path.join(OUT, "evaluacion"), config, summaries, results, main_iou=IOUS[0])
    n = summaries[IOUS[0]]["nuevo"]
    print(f"IoU {IOUS[0]}: P {n['precision']:.3f} R {n['recall']:.3f} F1 {n['f1']:.3f} "
          f"TP {n['tp']} FP {n['fp']} FN {n['fn']}")


if __name__ == "__main__":
    main()
