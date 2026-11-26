"""Barrido del umbral bajo de histéresis (M4) con daños 0.75, forzado, sobre batch_final.

Los modelos corren una vez por par al umbral más bajo; cada valor de histéresis solo
reparte las detecciones en principales (>= 0.75) y apoyo (>= h) y repite M4.
Reporta calibración (batch1+batch2 = p01-p29) y prueba (batch3 = p30-p53) por separado,
y guarda puntos/solape de view_check de cada par.
"""
import json
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.getcwd())
from src.evaluation.ground_truth import load_batch  # noqa: E402
from src.evaluation.metrics import evaluate_pair, summarize  # noqa: E402
from src.m3_damage.assignment.analyze import restrict_damages, split_support  # noqa: E402
from src.m4_comparison.report import build_report  # noqa: E402
from src.pipeline.orchestrator import PairPipeline, PipelineSettings  # noqa: E402

BATCH = "data/raw/own-data/batch_final"
OUT = "docs/resultados_sistema/corrida_final/barrido_histeresis"
T = 0.75
HYST = [None, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
IOU = 0.3
os.makedirs(OUT, exist_ok=True)

pairs = load_batch(BATCH)
settings = PipelineSettings(validate=False, hysteresis_threshold=None, damage_threshold=0.05)
pipe = PairPipeline.from_checkpoints()
vistas = {}
evals = {h: [] for h in HYST}
for truth in pairs:
    na, nb = os.path.basename(truth.path_a), os.path.basename(truth.path_b)
    p = pipe.analyze_pair(truth.path_a, truth.path_b, settings, name_a=na, name_b=nb, force=True)
    vistas[truth.par] = p.comparison["verificacion_vista"]
    for h in HYST:
        support = {}
        if h is not None:
            fa, fb = restrict_damages(p.a.analysis, h), restrict_damages(p.b.analysis, h)
            (ma, sa), (mb, sb) = split_support(fa, T), split_support(fb, T)
            ra, rb = ma.report, mb.report
            support = {"apoyo_a": sa.report["danos"], "apoyo_b": sb.report["danos"], "umbral_apoyo": h}
        else:
            ra, rb = restrict_damages(p.a.analysis, T).report, restrict_damages(p.b.analysis, T).report
        comp = build_report(ra, rb, settings.part_max_distance, settings.damage_max_distance,
                            modelos=pipe.checkpoints, vista=p.comparison["verificacion_vista"],
                            forzada=p.comparison["comparacion_forzada"], **support)
        evals[h].append(evaluate_pair(truth, ra, rb, comp, IOU))
    del p
    print(truth.par, vistas[truth.par], flush=True)

groups = {"todos": lambda par: True,
          "calibracion_b1b2": lambda par: int(par[1:]) <= 29,
          "prueba_b3": lambda par: int(par[1:]) >= 30}
rows = []
for h in HYST:
    for g, keep in groups.items():
        s = summarize([e for e in evals[h] if keep(e["par"])])
        m = s["matriz"]
        pre = m.get("preexistente", {})
        nv = m.get("no_visible", {})
        rows.append({"histeresis": h, "grupo": g, "pares": s["pares"],
                     "P": s["nuevo"]["precision"], "R": s["nuevo"]["recall"], "F1": s["nuevo"]["f1"],
                     "tp": s["nuevo"]["tp"], "fp": s["nuevo"]["fp"], "fn": s["nuevo"]["fn"],
                     "nuevos_falsos_por_par": s["nuevo"]["falsos_por_par"],
                     "acc_par": s["por_par"]["accuracy"], "exactos": s["por_par"]["exactos"],
                     "pre_bien": pre.get("preexistente", 0), "pre_total": sum(pre.values()),
                     "pre_como_nuevo": pre.get("nuevo", 0),
                     "nv_bien": nv.get("no_visible", 0), "nv_total": sum(nv.values())})

json.dump({"umbral_danos": T, "iou": IOU, "forzado": True, "filas": rows, "vistas": vistas},
          open(os.path.join(OUT, "barrido_histeresis.json"), "w", encoding="utf-8"), indent=1)


def f(x):
    return "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


md = ["# Barrido de la histéresis (batch_final, daños 0.75, forzado, IoU ≥ 0.3)", ""]
for g in groups:
    md += [f"## {g}", "", "| Histéresis | P | R | F1 | TP | FP | FN | nuevos falsos/par | acc. par | exactos | preexist. bien | preexist. → nuevo |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["grupo"] == g:
            md.append(f"| {f(r['histeresis']) if r['histeresis'] is not None else 'sin'} | {f(r['P'])} | {f(r['R'])} | {f(r['F1'])} | "
                      f"{r['tp']} | {r['fp']} | {r['fn']} | {f(r['nuevos_falsos_por_par'])} | {f(r['acc_par'])} | "
                      f"{r['exactos']}/{r['pares']} | {r['pre_bien']}/{r['pre_total']} | {r['pre_como_nuevo']} |")
    md.append("")
md += ["## Verificación de vista por par", "", "| Par | Puntos | Solape | Pasa (40 / 0.5) |", "|---|---|---|---|"]
for par, v in vistas.items():
    md.append(f"| {par} | {v['puntos']} | {v['solape']:.2f} | {'sí' if v['comparable'] else 'no'} |")
open(os.path.join(OUT, "barrido_histeresis.md"), "w", encoding="utf-8").write("\n".join(md))
print("listo")
