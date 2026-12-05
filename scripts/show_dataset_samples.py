"""Lámina de muestras de los cuatro conjuntos de datos, sin y con anotaciones.

Para cada conjunto (Roboflow Car-Parts, HITL partes, CarDD y HITL daños) toma
cuatro imágenes de la partición de prueba y las muestra en dos filas: la imagen
original y la misma imagen con sus polígonos de segmentación dibujados.

Uso (desde la raíz del proyecto):
    venv_cuda\\Scripts\\python scripts\\show_dataset_samples.py --out data\\processed\\exploracion
    venv_cuda\\Scripts\\python scripts\\show_dataset_samples.py --seed 7 --n 4 --split val
"""
import argparse
import colorsys
import json
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = os.path.join("data", "raw")
HITL_IMG = os.path.join(R, "Car parts and car damages dataset")
CARDD = os.path.join(R, "CarDD_release", "CarDD_release", "CarDD_COCO")
SPLITS = {"train": ("train", "train", "train2017"), "val": ("valid", "val", "val2017"),
          "test": ("test", "test", "test2017")}
CELL = (640, 480)  # ancho, alto de cada celda (las imágenes se ajustan sin deformarse)


def datasets(split):
    rf, hitl, cardd = SPLITS[split]
    return {
        "Roboflow Car-Parts": (os.path.join(R, "Car parts coco-segmentation", rf, "_annotations.coco.json"),
                               os.path.join(R, "Car parts coco-segmentation", rf)),
        "HITL partes": (os.path.join(R, "hitl_parts_coco", f"instances_{hitl}.json"),
                        os.path.join(HITL_IMG, "Car parts dataset", "File1", "img")),
        "CarDD": (os.path.join(CARDD, "annotations", f"instances_{cardd}.json"), os.path.join(CARDD, cardd)),
        "HITL daños": (os.path.join(R, "hitl_damages_coco", f"instances_{hitl}.json"),
                       os.path.join(HITL_IMG, "Car damages dataset", "File1", "img")),
    }


def palette(n):
    """n colores bien separados en tono (RGB 0-255)."""
    return [tuple(int(c * 255) for c in colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.85, 0.95)) for i in range(n)]


def imread(path):
    """Lectura RGB que tolera rutas con acentos o espacios en Windows."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def polygons(seg, h, w):
    """Polígonos de una anotación COCO (lista de polígonos o RLE)."""
    if isinstance(seg, list):
        return [np.array(p, dtype=np.float32).reshape(-1, 2).round().astype(np.int32) for p in seg if len(p) >= 6]
    from pycocotools import mask as mask_utils  # RLE (iscrowd=1)
    rle = mask_utils.frPyObjects(seg, h, w) if isinstance(seg["counts"], list) else seg
    m = mask_utils.decode(rle).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2) for c in cs if len(c) >= 3]


def draw(img, anns, cats, colors, alpha=0.45, labels=True):
    """Rellena cada instancia con transparencia, contorno y nombre de la clase."""
    h, w = img.shape[:2]
    over, out = img.copy(), img.copy()
    thick = max(2, round(max(h, w) / 400))
    items = []
    for a in sorted(anns, key=lambda a: -a.get("area", 0)):  # las grandes primero, las pequeñas encima
        col = colors[a["category_id"]]
        polys = polygons(a["segmentation"], h, w)
        if not polys:
            continue
        cv2.fillPoly(over, polys, col)
        items.append((polys, col, cats[a["category_id"]], a["bbox"]))
    out = cv2.addWeighted(over, alpha, out, 1 - alpha, 0)
    for polys, col, _, _ in items:
        cv2.polylines(out, polys, True, col, thick, cv2.LINE_AA)
    if labels:
        fs = max(0.45, max(h, w) / 1400)
        for _, col, name, (x, y, bw, bh) in items:
            (tw, th), base = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            tx = int(np.clip(x + bw / 2 - tw / 2, 0, w - tw))
            ty = int(np.clip(y + bh / 2 + th / 2, th + 2, h - 2))
            cv2.rectangle(out, (tx - 2, ty - th - 2), (tx + tw + 2, ty + base), col, -1)
            cv2.putText(out, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def fit(img, size=CELL, bg=255):
    """Redimensiona sin deformar y centra sobre un lienzo del tamaño de la celda."""
    W, H = size
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    r = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), bg, np.uint8)
    y0, x0 = (H - r.shape[0]) // 2, (W - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def sample(coco, img_dir, n, rng, min_ann=2, max_ann=25):
    """Elige n imágenes existentes con un número legible de instancias."""
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    ids = [i["id"] for i in coco["images"] if min_ann <= len(by_img.get(i["id"], [])) <= max_ann
           and os.path.exists(os.path.join(img_dir, i["file_name"]))]
    if len(ids) < n:  # relaja el filtro si el conjunto es pequeño
        ids = [i["id"] for i in coco["images"] if by_img.get(i["id"])
               and os.path.exists(os.path.join(img_dir, i["file_name"]))]
    imgs = {i["id"]: i for i in coco["images"]}
    return [(imgs[i], by_img[i]) for i in rng.sample(ids, min(n, len(ids)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("data", "processed", "exploracion"))
    ap.add_argument("--split", default="test", choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=4, help="imágenes por conjunto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-labels", action="store_true", help="no escribir el nombre de la clase")
    ap.add_argument("--per-set", action="store_true", help="guardar además una lámina por conjunto")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    rng = random.Random(args.seed)

    rows = []  # (conjunto, [originales], [anotadas])
    for name, (ann_file, img_dir) in datasets(args.split).items():
        coco = json.load(open(ann_file, encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        colors = dict(zip(sorted(cats), palette(len(cats))))
        raw, annotated = [], []
        for info, anns in sample(coco, img_dir, args.n, rng):
            img = imread(os.path.join(img_dir, info["file_name"]))
            raw.append(fit(img))
            annotated.append(fit(draw(img, anns, cats, colors, labels=not args.no_labels)))
        rows.append((name, raw, annotated))
        print(f"{name}: {len(raw)} imágenes de {os.path.basename(ann_file)}")

    def sheet(rows, path):
        n = max(len(r[1]) for r in rows)
        fig, axes = plt.subplots(2 * len(rows), n, figsize=(3.6 * n, 2.95 * 2 * len(rows)), squeeze=False)
        for k, (name, raw, annotated) in enumerate(rows):
            for j in range(n):
                for r, imgs in enumerate((raw, annotated)):
                    ax = axes[2 * k + r, j]
                    ax.axis("off")
                    if j < len(imgs):
                        ax.imshow(imgs[j])
            axes[2 * k, 0].text(-0.06, 0.5, "Original", transform=axes[2 * k, 0].transAxes,
                                rotation=90, va="center", ha="right")
            axes[2 * k + 1, 0].text(-0.06, 0.5, "Anotada", transform=axes[2 * k + 1, 0].transAxes,
                                    rotation=90, va="center", ha="right")
            axes[2 * k, 0].text(-0.14, 0.0, name, transform=axes[2 * k, 0].transAxes, rotation=90,
                                va="center", ha="right", fontsize=14, fontweight="bold")
        fig.subplots_adjust(left=0.07, right=0.995, top=0.995, bottom=0.005, wspace=0.03, hspace=0.04)
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print("Guardado:", path)

    sheet(rows, os.path.join(args.out, f"muestras_conjuntos_{args.split}.png"))
    if args.per_set:
        for row in rows:
            slug = row[0].lower().replace(" ", "_").replace("ñ", "n").replace("-", "_")
            sheet([row], os.path.join(args.out, f"muestras_{slug}_{args.split}.png"))


if __name__ == "__main__":
    main()
