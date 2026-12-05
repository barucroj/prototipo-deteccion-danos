"""Construye un banco de fondos SIN vehiculos a partir de fotos reales de calle.

Zona prohibida por imagen = union de:
  * anotaciones COCO (si se pasa --coco para esa carpeta)
  * mascaras de Mask R-CNN de cualquier vehiculo (score > det_thr), dilatadas
Se buscan recortes con < max_car de zona prohibida y ademas cada recorte se vuelve a pasar
por el detector. Los fondos NO salen de batch3, que queda como conjunto de prueba.

Uso:
  python scripts/vehicle_seg/build_backgrounds.py --images <dir1> <dir2> ... [--coco <ann1.json|none> ...]
                                      --out data/processed/vehicle_seg/backgrounds
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.m1_preprocessing.vehicle_seg.detector import VehicleDetector  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png"}


def coco_union(ann_path: Path | None) -> dict[str, list]:
    """file_name -> lista de poligonos."""
    if ann_path is None:
        return {}
    d = json.loads(ann_path.read_text(encoding="utf-8"))
    names = {str(im["id"]): im["file_name"] for im in d["images"]}
    out: dict[str, list] = {}
    for a in d["annotations"]:
        seg = a["segmentation"]
        seg = json.loads(seg) if isinstance(seg, str) else seg
        if isinstance(seg, list):
            out.setdefault(names[str(a["image_id"])], []).extend(seg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", type=Path, required=True)
    ap.add_argument("--coco", nargs="*", default=None, help="un json por carpeta, o 'none'")
    ap.add_argument("--out", type=Path, default=Path("data/processed/vehicle_seg/backgrounds"))
    ap.add_argument("--min-side", type=float, default=0.3)
    ap.add_argument("--max-car", type=float, default=0.005)
    ap.add_argument("--per-image", type=int, default=3)
    ap.add_argument("--tries", type=int, default=80)
    ap.add_argument("--det-thr", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="muestrea al azar N imagenes por carpeta")
    args = ap.parse_args()
    cocos = args.coco or ["none"] * len(args.images)
    assert len(cocos) == len(args.images)
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    det = VehicleDetector("cuda" if torch.cuda.is_available() else "cpu", score_thr=args.det_thr, max_side=800)
    stats = {"imgs": 0, "saved": 0, "rej_flat": 0, "rej_vehicle": 0}

    for img_dir, coco in zip(args.images, cocos):
        polys = coco_union(None if coco.lower() == "none" else Path(coco))
        files = sorted(x for x in img_dir.rglob("*") if x.suffix.lower() in EXTS)
        if args.limit and len(files) > args.limit:
            files = sorted(rng.sample(files, args.limit))
        for p in files:
            img = cv2.imread(str(p))
            if img is None:
                continue
            stats["imgs"] += 1
            h, w = img.shape[:2]
            forbid = np.zeros((h, w), np.uint8)
            for poly in polys.get(p.name, []):
                cv2.fillPoly(forbid, [np.array(poly, np.float32).reshape(-1, 2).astype(np.int32)], 1)
            for d in det.detect(np.ascontiguousarray(img[:, :, ::-1])):
                forbid |= (d["mask"] > 0.3).astype(np.uint8)
                x1, y1, x2, y2 = map(int, d["box"])
                forbid[max(0, y1):y2, max(0, x1):x2] = 1  # caja completa: mas conservador
            k = max(3, int(0.03 * min(h, w)) | 1)
            forbid = cv2.dilate(forbid, np.ones((k, k), np.uint8))
            integral = cv2.integral(forbid)

            found = 0
            for _ in range(args.tries):
                cw, ch = int(rng.uniform(args.min_side, 1.0) * w), int(rng.uniform(args.min_side, 1.0) * h)
                if cw < 96 or ch < 96:
                    continue
                x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
                s = integral[y + ch, x + cw] - integral[y, x + cw] - integral[y + ch, x] + integral[y, x]
                if s > args.max_car * cw * ch:
                    continue
                crop = img[y:y + ch, x:x + cw]
                if cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() < 18:
                    stats["rej_flat"] += 1
                    continue
                if det.detect(np.ascontiguousarray(crop[:, :, ::-1])):
                    stats["rej_vehicle"] += 1
                    continue
                cv2.imwrite(str(args.out / f"{img_dir.parent.name}_{p.stem}_{found}.jpg"), crop)
                found += 1
                stats["saved"] += 1
                if found >= args.per_image:
                    break
    print(f"{stats['saved']} fondos -> {args.out} | {stats}")


if __name__ == "__main__":
    main()
