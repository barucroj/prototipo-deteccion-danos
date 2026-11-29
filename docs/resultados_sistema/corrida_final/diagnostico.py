"""Diagnóstico de batch_final: causa de cada daño nuevo perdido a 0.75 y recall por clase por umbral."""
import collections
import json
import os
import sys

E = "data/processed/eval"
OUT = "docs/resultados_sistema/corrida_final/diagnostico"
os.makedirs(OUT, exist_ok=True)


def pairs_of(path):
    ev = json.load(open(path, encoding="utf-8"))
    def find(o):
        if isinstance(o, dict):
            if isinstance(o.get("pares"), list) and o["pares"] and "danos" in o["pares"][0]:
                return o["pares"]
            for v in o.values():
                r = find(v)
                if r: return r
        elif isinstance(o, list):
            for v in o:
                r = find(v)
                if r: return r
    return find(ev)


def iomin(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])))


p75 = {p["par"]: p for p in pairs_of(f"{E}/final_force_0.75/evaluacion.json")}
p30 = {p["par"]: p for p in pairs_of(f"{E}/final_force_0.3/evaluacion.json")}
rows, causes = [], collections.Counter()
for par in sorted(p75):
    rep75 = json.load(open(f"{E}/final_force_0.75/pares/{par}/reporte_par.json", encoding="utf-8"))
    by_b = {d["id_b"]: d for d in rep75["danos"] if d.get("id_b")}
    b30 = json.load(open(f"{E}/final_force_0.3/pares/{par}/B.json", encoding="utf-8"))["danos"]
    d30 = {(x["id"]): x for x in p30[par]["danos"]}
    for x in p75[par]["danos"]:
        if x["estado_real"] != "nuevo":
            continue
        st = x["estado_predicho"]; extra = ""
        if st == "nuevo":
            r = by_b.get(x["id_b"], {})
            cause = "acierto, con parte" if r.get("parte_id") else "acierto, SIN parte asignada"
            extra = r.get("parte") or ""
        elif st == "preexistente":
            r = by_b.get(x["id_b"], {})
            cause = "M4: emparejado con A por histéresis" if r.get("histeresis") else f"M4: emparejado con A ({r.get('metodo')})"
            extra = r.get("parte") or ""
        elif st == "no_detectado":
            y = d30.get(x["id"])
            if y and y["estado_predicho"] != "no_detectado":
                cause = "confianza baja (sí a 0.30)"
                extra = f"a 0.30 queda {y['estado_predicho']}"
            elif any(iomin(x["bbox_real_b"], d["bbox"]) >= 0.5 for d in b30):
                cause = "mal localizado (detección encima, IoU < 0.3)"
            else:
                cause = "M3 no lo ve (nada ni a 0.30)"
        else:
            cause = f"otro: {st}"
        causes[cause] += 1
        rows.append((par, x["tipo"], st, cause, extra))

# recall por clase por umbral (barrido)
sw = json.load(open("docs/resultados_sistema/corrida_final/barrido_umbral/barrido_umbral.json", encoding="utf-8"))
per = {}
for r in sw["detalle"]:
    if r["min_iou"] != 0.3:
        continue
    c = collections.defaultdict(lambda: [0, 0])
    for p in r["pares"]:
        for x in p["danos"]:
            if x["estado_real"] == "nuevo":
                c[x["tipo"]][0] += 1; c[x["tipo"]][1] += x["estado_predicho"] == "nuevo"
    per[r["umbral_danos"]] = c
types = sorted({t for c in per.values() for t in c})

md = [f"# Diagnóstico de batch_final ({len(p75)} pares, {sum(causes.values())} daños nuevos)", "",
      "v3_mix, histéresis 0.3, comparación forzada, IoU ≥ 0.3. Causa de cada daño nuevo con umbral 0.75.", "",
      "## Causas", "", "| Causa | Daños |", "|---|---|"]
md += [f"| {k} | {v} |" for k, v in causes.most_common()] + ["", "## Detalle", "",
       "| Par | Tipo | Estado a 0.75 | Causa | Nota |", "|---|---|---|---|---|"]
md += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
md += ["", "## Recall de daños nuevos por clase y umbral", "",
       "| Umbral | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
for th in sorted(per):
    md.append(f"| {th:.2f} | " + " | ".join(f"{per[th][t][1]}/{per[th][t][0]}" for t in types) + " |")
open(os.path.join(OUT, "diagnostico.md"), "w", encoding="utf-8").write("\n".join(md))
print("listo")
