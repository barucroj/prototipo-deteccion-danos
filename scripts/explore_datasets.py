"""Exploración de los conjuntos de datos de partes y de daños (capítulo 6, ciclo 1).

Lee las anotaciones COCO originales de ``data/raw`` y genera:
  * instancias_por_clase.png       instancias de cada clase en las tres particiones
  * tamano_relativo_instancias.png área de cada instancia respecto de su imagen
  * resumen_exploracion.json       imágenes, instancias, tamaños y clases por partición

Uso (desde la raíz del proyecto):
    venv_cuda\Scripts\python scripts\explore_datasets.py --out data\processed\exploracion
"""
import argparse
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

R = os.path.join("data", "raw")
SETS = {
    "Roboflow Car-Parts (47 clases)": [os.path.join(R, "Car parts coco-segmentation", s, "_annotations.coco.json")
                                       for s in ("train", "valid", "test")],
    "HITL partes (21 clases)": [os.path.join(R, "hitl_parts_coco", f"instances_{p}.json") for p in ("train", "val", "test")],
    "CarDD (6 tipos de daño)": [os.path.join(R, "CarDD_release", "CarDD_release", "CarDD_COCO", "annotations",
                                             f"instances_{p}2017.json") for p in ("train", "val", "test")],
    "HITL daños (8 tipos de daño)": [os.path.join(R, "hitl_damages_coco", f"instances_{p}.json")
                                     for p in ("train", "val", "test")],
}
BLUE = "#2F6DB5"


def load(files):
    """Conteo por clase, fracción de área por instancia y resumen por partición."""
    counts, fracs, summary = collections.Counter(), [], {}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        imgs = {i["id"]: i for i in d["images"]}
        per_img = collections.Counter(a["image_id"] for a in d["annotations"])
        summary[os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)] = {
            "imagenes": len(imgs), "instancias": len(d["annotations"]),
            "sin_anotaciones": sum(1 for i in imgs if per_img[i] == 0),
            "tamanos_distintos": len({(i["width"], i["height"]) for i in imgs.values()})}
        for a in d["annotations"]:
            counts[cats[a["category_id"]]] += 1
            im = imgs[a["image_id"]]
            fracs.append((a.get("area") or a["bbox"][2] * a["bbox"][3]) / (im["width"] * im["height"]))
    counts.pop("car-parts", None)  # supercategoría de Roboflow sin instancias
    return counts, np.array(fracs), summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "processed", "exploracion"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    data = {k: load(v) for k, v in SETS.items()}

    fig, axes = plt.subplots(1, 4, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.25, 1, 1, 1]})
    for ax, (k, (c, _, _)) in zip(axes, data.items()):
        items = c.most_common()
        names, vals = [n for n, _ in items][::-1], [v for _, v in items][::-1]
        ax.barh(names, vals, color=BLUE, height=0.7)
        ax.set_title(k, fontsize=12)
        ax.tick_params(axis="y", labelsize=8 if len(names) > 25 else 10)
        ax.set_xlabel("Instancias (todas las particiones)")
        ax.grid(axis="x", color="#ddd", lw=0.6)
        ax.set_axisbelow(True)
        ax.text(vals[0], names[0], f" {vals[0]:,}", va="center", fontsize=9)
        ax.text(vals[-1], names[-1], f" {vals[-1]:,}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "instancias_por_clase.png"), dpi=200)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    labels = list(data)[::-1]
    ax.boxplot([data[k][1] * 100 for k in labels], vert=False, whis=(5, 95), showfliers=False, patch_artist=True,
               widths=0.5, tick_labels=labels, medianprops={"color": "#111", "lw": 1.6},
               boxprops={"facecolor": "#C9DAF0", "edgecolor": BLUE}, whiskerprops={"color": BLUE},
               capprops={"color": BLUE})
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Área de la instancia respecto de la imagen (%), escala logarítmica")
    ax.grid(axis="x", color="#ddd", lw=0.6, which="both")
    ax.set_axisbelow(True)
    for i, k in enumerate(labels, 1):
        m = np.median(data[k][1] * 100)
        ax.text(m, i + 0.33, f"mediana {m:.2f} %", ha="center", fontsize=9)
    ax.text(0.99, -0.2, "Caja: percentiles 25 a 75. Bigotes: percentiles 5 a 95.", transform=ax.transAxes,
            ha="right", fontsize=9, color="#444")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "tamano_relativo_instancias.png"), dpi=200)

    out = {k: {"particiones": s, "clases": dict(c.most_common()),
               "mediana_area_pct": round(float(np.median(f) * 100), 3),
               "instancias_menores_1pct": round(float((f < 0.01).mean() * 100), 1)}
           for k, (c, f, s) in data.items()}
    json.dump(out, open(os.path.join(args.out, "resumen_exploracion.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for k, v in out.items():
        print(k, v["mediana_area_pct"], v["instancias_menores_1pct"])


if __name__ == "__main__":
    main()
