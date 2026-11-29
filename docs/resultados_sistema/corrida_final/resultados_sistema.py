"""Tabla de métricas del sistema completo (M1→M4) en batch_final → docs/resultados_sistema/resultados_sistema.csv.

Fuentes (todas con el GT corregido de p06):
- docs/resultados_sistema/corrida_final/evaluacion/       corrida forzada, daños 0.75 (configuración final)
- data/processed/eval/final_0.75/          sin forzar, daños 0.75
- data/processed/eval/final_force_0.3/     forzada, daños 0.3
- docs/resultados_sistema/corrida_final/barrido_umbral/   barrido del umbral de daños (forzado, histéresis 0.3)

Subconjuntos: todos (p01-p53), calibración (batch1+batch2 = p01-p29) y prueba
independiente (batch3 = p30-p53).
"""
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from src.evaluation.metrics import summarize  # noqa: E402

T = os.path.join(ROOT, "docs", "resultados_sistema", "corrida_final")
E = os.path.join(ROOT, "data", "processed", "eval")
SUBSETS = {"batch_final (p01-p53)": lambda n: True,
           "calibracion: batch1+batch2 (p01-p29)": lambda n: n <= 29,
           "prueba: batch3 (p30-p53)": lambda n: n >= 30}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def row(config, subset, pairs, iou, forced, threshold, hysteresis, source, note=""):
    s = summarize(pairs)
    n, p, m = s["nuevo"], s["por_par"], s["matriz"]
    pre = m["preexistente"]
    r = lambda v: "" if v is None else round(v, 4)
    return {"configuracion": config, "conjunto": subset, "pares": s["pares"], "forzado": forced,
            "umbral_danos": threshold, "histeresis": hysteresis, "iou_min": iou,
            "precision_nuevos": r(n["precision"]), "recall_nuevos": r(n["recall"]), "f1_nuevos": r(n["f1"]),
            "nuevos_reales": n["soporte"], "tp": n["tp"], "fp": n["fp"], "fn": n["fn"],
            "nuevos_falsos_por_par": r(n["falsos_por_par"]),
            "accuracy_par": r(p["accuracy"]), "par_tp": p["tp"], "par_fp": p["fp"], "par_fn": p["fn"],
            "par_tn": p["tn"], "pares_exactos": p["exactos"],
            "danos_reales": s["deteccion"]["reales"], "detectados": s["deteccion"]["detectados"],
            "recall_deteccion": r(s["deteccion"]["recall"]), "tipo_correcto": r(s["tipos"]["accuracy"]),
            "preexistentes_reales": sum(pre.values()), "preexistentes_bien": pre["preexistente"],
            "pares_bloqueados_vista": s["pares_bloqueados"], "fuente": source, "notas": note}


def main():
    rows = []
    evals = [("FINAL: forzado, daños 0.75", os.path.join(T, "evaluacion"), True, 0.75, "configuracion final"),
             ("sin forzar, daños 0.75", os.path.join(E, "final_0.75"), False, 0.75,
              "view_check bloquea pares reales de la misma vista"),
             ("forzado, daños 0.3", os.path.join(E, "final_force_0.3"), True, 0.3, "mas recall, muchos falsos")]
    for config, folder, forced, threshold, note in evals:
        record = load(os.path.join(folder, "evaluacion.json"))
        for res in record["resultados"]:
            for subset, keep in SUBSETS.items():
                pairs = [p for p in res["pares"] if keep(int(p["par"][1:]))]
                rows.append(row(config, subset, pairs, res["min_iou"], forced, threshold, 0.3,
                                os.path.relpath(folder, ROOT), note))

    sweep = load(os.path.join(T, "barrido_umbral", "barrido_umbral.json"))
    for res in sweep["detalle"]:
        if res["min_iou"] != 0.3:
            continue
        rows.append(row("barrido de umbral, forzado", "batch_final (p01-p53)", res["pares"], 0.3, True,
                        res["umbral_danos"], 0.3, "docs/resultados_sistema/corrida_final/barrido_umbral"))

    out = os.path.join(ROOT, "docs", "resultados_sistema", "resultados_sistema.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("escrito", out, len(rows), "filas")


if __name__ == "__main__":
    main()
