"""Regla de adopción de ``car_parts/v3_mix`` frente a ``car_parts/v3_10c`` (decidida el 2026-11-06).

Uso:
    python -m src.m2_parts.decide_mix --roboflow DIR/compare_10c_roboflow_test.json
        --hitl DIR/compare_10c_hitl_test.json [--candidate v3_mix] [--reference v3_10c]
        [--iou segm] [--output DIR]

Ambos reportes vienen de :mod:`src.m2_parts.compare_10c` en el split de
**prueba**, con ``--reference`` igual al modelo de referencia. ``v3_mix`` se
adopta si, en el AP elegido (AP@0.5:0.95 de máscara por defecto, la métrica que
elige la época y la salida que consume M3):

1. **no** empeora de forma distinguible en la prueba de Roboflow: el intervalo al
   95 % de ``candidate - reference`` no queda todo bajo cero. Con 16 imágenes el
   intervalo es ancho, así que esto solo prueba no inferioridad, nunca mejora;
2. **mejora** en la prueba de HITL (el intervalo queda todo sobre cero), **solo
   si** ``hitl_aligned`` (``--hitl-aligned``) indica que el criterio de HITL está
   alineado con Roboflow (actualizado el 2026-11-06). Mientras tanto la decisión
   depende solo de la regla 1 y HITL se reporta aparte.

El otro AP (caja) se reporta al lado, sin decidir. La prueba de HITL puede ser
optimista (:data:`src.m2_parts.compare_10c.HITL_WARNING`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from src.m2_parts.compare_10c import HITL_WARNING

IOU_NAMES = {"bbox": "caja", "segm": "máscara"}


def _difference(report: dict, dataset: str, candidate: str, reference: str, iou: str) -> dict:
    if report.get("dataset") != dataset:
        raise ValueError(f"expected a {dataset!r} report, got {report.get('dataset')!r}")
    if report.get("split") != "test":
        raise ValueError(f"the {dataset} report is on split {report.get('split')!r}; the rule needs 'test'")
    if report.get("reference") != reference:
        raise ValueError(f"the {dataset} report uses reference {report.get('reference')!r}, not {reference!r}")
    try:
        return report["differences_vs_reference"][candidate][iou]["AP"]
    except KeyError:
        raise ValueError(f"the {dataset} report has no {iou} difference for {candidate!r}") from None


def not_worse(diff: dict) -> Optional[bool]:
    """El intervalo no queda todo bajo cero (``None`` sin intervalo)."""
    high = diff["ci95"]["high"]
    return None if high is None else high >= 0


def improves(diff: dict) -> Optional[bool]:
    """El intervalo queda todo sobre cero (``None`` sin intervalo)."""
    low = diff["ci95"]["low"]
    return None if low is None else low > 0


NOT_ALIGNED = ("El criterio de etiqueta de HITL todavia no esta alineado con Roboflow: el test de "
               "HITL se reporta aparte y no cuenta para la decision.")


def decide(roboflow: dict, hitl: dict, candidate: str = "v3_mix", reference: str = "v3_10c",
           iou: str = "segm", hitl_aligned: bool = False) -> dict:
    """Aplica la regla sobre ``iou`` y reporta también el otro AP."""
    out = {"candidate": candidate, "reference": reference, "decides_on": iou, "hitl_aligned": hitl_aligned,
           "warning": HITL_WARNING if hitl_aligned else f"{NOT_ALIGNED} {HITL_WARNING}", "by_iou": {}}
    for kind in ("segm", "bbox"):
        try:
            r = _difference(roboflow, "roboflow", candidate, reference, kind)
            h = _difference(hitl, "hitl", candidate, reference, kind)
        except ValueError:
            if kind == iou:
                raise
            continue
        ok_r, ok_h = not_worse(r), improves(h)
        out["by_iou"][kind] = {
            "roboflow": {"difference": r["value"], "ci95": r["ci95"], "no_empeora": ok_r},
            "hitl": {"difference": h["value"], "ci95": h["ci95"], "mejora": ok_h},
            "cumple": bool(ok_r and (ok_h or not hitl_aligned)),
        }
    out["adopt"] = out["by_iou"][iou]["cumple"]
    return out


def _ci(d):
    ci = d["ci95"]
    if d["difference"] is None or ci["low"] is None:
        return "-"
    return f"{d['difference']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}]"


def render_markdown(decision: dict) -> str:
    c, r = decision["candidate"], decision["reference"]
    hitl_rule = ("**y** en el test de HITL el IC queda por encima de cero." if decision["hitl_aligned"] else
                 "El test de HITL se reporta aparte y **no cuenta** (criterio sin alinear).")
    lines = [f"# ¿Se adopta {c}? — {'SÍ' if decision['adopt'] else 'NO'}", "",
             f"Regla (AP de {IOU_NAMES[decision['decides_on']]} @0.5:0.95, {c} − {r}, IC 95 % "
             "bootstrap pareado por imagen): en el test de Roboflow el IC no queda por debajo de cero "
             f"(no inferioridad; con 16 imágenes no cuenta como mejora). {hitl_rule}", "",
             f"> {decision['warning']}", "",
             "| AP | test de Roboflow | ¿no empeora? | test de HITL | ¿mejora? | cumple |",
             "|---|---|---|---|---|---|"]
    for kind, d in decision["by_iou"].items():
        mark = " (decide)" if kind == decision["decides_on"] else ""
        yes = {True: "sí", False: "no", None: "sin datos"}
        lines.append(f"| {IOU_NAMES[kind]}{mark} | {_ci(d['roboflow'])} | {yes[d['roboflow']['no_empeora']]} | "
                     f"{_ci(d['hitl'])} | {yes[d['hitl']['mejora']]} | {'sí' if d['cumple'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="Apply the v3_mix adoption rule to two compare_10c reports.")
    p.add_argument("--roboflow", required=True, help="compare_10c_roboflow_test.json")
    p.add_argument("--hitl", required=True, help="compare_10c_hitl_test.json")
    p.add_argument("--candidate", default="v3_mix")
    p.add_argument("--reference", default="v3_10c")
    p.add_argument("--iou", choices=("segm", "bbox"), default="segm")
    p.add_argument("--hitl-aligned", action="store_true",
                   help="Count the HITL test (only once its labeling criterion is aligned with Roboflow).")
    p.add_argument("--output", default=None, help="Folder for decision_v3_mix.json/.md (default: the Roboflow report's).")
    args = p.parse_args(argv)
    with open(args.roboflow, encoding="utf-8") as f:
        roboflow = json.load(f)
    with open(args.hitl, encoding="utf-8") as f:
        hitl = json.load(f)
    decision = decide(roboflow, hitl, args.candidate, args.reference, args.iou, args.hitl_aligned)
    output = args.output or os.path.dirname(os.path.abspath(args.roboflow))
    os.makedirs(output, exist_ok=True)
    stem = os.path.join(output, f"decision_{args.candidate}")
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(decision, f, indent=2, ensure_ascii=False)
    text = render_markdown(decision)
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write(text)
    if hasattr(sys.stdout, "reconfigure"):  # la consola de Windows es cp1252 y el reporte tiene "−"
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return decision


if __name__ == "__main__":
    main()
