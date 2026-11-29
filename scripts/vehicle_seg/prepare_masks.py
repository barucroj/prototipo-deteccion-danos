"""Extrae la mascara del vehiculo de imagenes con fondo ya removido (fondo solido blanco/negro).

El fondo se estima con los pixeles del borde y se toma como fondo solo la region
"parecida al color de fondo" CONECTADA al borde (flood fill). Asi un auto blanco
sobre fondo blanco no pierde su interior.

Uso:
  python scripts/vehicle_seg/prepare_masks.py --input <batch>/images [<batch2>/images ...]

Salida:
  data/processed/vehicle_seg/train_src/images/<batch>__<nombre>.jpg   (copia)
  data/processed/vehicle_seg/train_src/masks/<batch>__<nombre>.png    (255 = vehiculo)
  data/processed/vehicle_seg/train_src/preview/<batch>__<nombre>.jpg  (control visual)
  data/processed/vehicle_seg/train_src/manifest.csv                   (escena, fondo, cobertura, duplicados)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png"}


def border_pixels(img: np.ndarray, w: int = 4) -> np.ndarray:
    return np.concatenate([img[:w].reshape(-1, 3), img[-w:].reshape(-1, 3),
                           img[:, :w].reshape(-1, 3), img[:, -w:].reshape(-1, 3)])


def extract_mask(bgr: np.ndarray, tol: float = 6.0, flat_std: float = 1.5,
                 close_frac: float = 0.04) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (mascara uint8 {0,255}, color de fondo BGR)."""
    bg = np.median(border_pixels(bgr), axis=0)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    dist = np.linalg.norm(lab - bg_lab, axis=2)
    # El fondo sintetico es plano (varianza ~0); llantas/sombras casi negras tienen textura.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (7, 7))
    std = np.sqrt(np.maximum(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0))
    near_bg = ((dist < tol) & (std < flat_std)).astype(np.uint8)

    # Fondo = componentes "parecidas al fondo" que tocan el borde
    n, labels = cv2.connectedComponents(near_bg, connectivity=4)
    edge_ids = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge_ids = edge_ids[edge_ids != 0]
    background = np.isin(labels, edge_ids)
    fg = (~background).astype(np.uint8)

    # Limpieza: quita motas (artefactos JPEG) y conserva componentes grandes
    h, w = fg.shape
    k = max(3, int(min(h, w) * 0.004) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # Cierre: rellena huecos estrechos (aro de llantas muy oscuras entre rin y salpicadera,
    # uniones de puertas) y reconecta el rin con la carroceria.
    kc = max(5, int(min(h, w) * close_frac) | 1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    # Un solo vehiculo por imagen: conserva la componente mayor (quita manchas sobrantes)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        fg = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return fg * 255, bg


def scene_id(batch: str, name: str) -> str:
    """p03_duster-right-door1_A -> batch1/p03 (A y B son la misma escena)."""
    m = re.match(r"(p\d+)", name)
    return f"{batch}/{m.group(1) if m else name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/processed/vehicle_seg/train_src"))
    ap.add_argument("--tol", type=float, default=6.0)
    args = ap.parse_args()

    for sub in ["images", "masks", "preview"]:
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    rows, seen = [], {}
    for folder in args.input:
        batch = folder.parent.name if folder.name == "images" else folder.name
        for p in sorted(x for x in folder.iterdir() if x.suffix.lower() in EXTS):
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            dup_of = seen.get(digest, "")
            key = f"{batch}__{p.stem}"
            seen.setdefault(digest, key)

            bgr = cv2.imread(str(p))
            mask, bg = extract_mask(bgr, args.tol)
            shutil.copy2(p, args.out / "images" / f"{key}{p.suffix.lower()}")
            cv2.imwrite(str(args.out / "masks" / f"{key}.png"), mask)

            prev = bgr.copy()
            prev[mask == 0] = (prev[mask == 0] * 0.3 + np.array([255, 0, 255]) * 0.7).astype(np.uint8)
            s = 640 / max(prev.shape[:2])
            cv2.imwrite(str(args.out / "preview" / f"{key}.jpg"), cv2.resize(prev, None, fx=s, fy=s))

            rows.append({
                "key": key, "file": f"{key}{p.suffix.lower()}", "scene": scene_id(batch, p.stem),
                "bg_color": "white" if bg.mean() > 128 else "black",
                "coverage": round(float((mask > 0).mean()), 4),
                "duplicate_of": dup_of,
            })

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} imagenes | {sum(not r['duplicate_of'] for r in rows)} unicas | "
          f"{len({r['scene'] for r in rows})} escenas -> {args.out}")


if __name__ == "__main__":
    main()
