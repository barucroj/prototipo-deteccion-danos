"""Corre el modelo de partes vigente (car_parts/v3_mix) sobre un par A/B y guarda el resultado.

Igual que el orquestador: carga con EXIF, iguala el tamaño del par (la foto grande se reduce al
lado largo de la chica) y conserva las partes con confianza >= 0.7.

Escribe en docs/presentacion/, por foto:
  partes_modelo_<nombre>_original.jpg   la foto que entra al modelo
  partes_modelo_<nombre>_mascaras.jpg   máscaras, contornos, cajas, clase y confianza
  partes_modelo_<nombre>.json           salida de M2: una entrada por parte detectada

Uso: python docs/presentacion/run_parts_model.py <foto_A> <foto_B> [--threshold 0.7]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.detection_common.predict import load_checkpoint  # noqa: E402
from src.m1_preprocessing.pair_size import limit_long_side  # noqa: E402
from src.m1_preprocessing.pipeline import load_image  # noqa: E402
from src.m3_damage.assignment.analyze import DEFAULT_PART_THRESHOLD, detect  # noqa: E402

OUT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "checkpoints" / "car_parts" / "v3_mix" / "best_model.pth"
ES = {"bumper": "defensa", "door": "puerta", "fender": "salpicadera", "glass": "cristal",
      "grille": "parrilla", "hood": "cofre", "light": "faro/calavera", "mirror": "espejo",
      "trunk": "cajuela", "wheel": "rueda"}
PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128)]
CLASSES = sorted(ES)


def draw(img, det):
    h, w = img.shape[:2]
    s = max(h, w) / 1000
    thick, font = max(2, int(round(3 * s))), max(0.5, 0.7 * s)
    color_of = {c: PALETTE[i][::-1] for i, c in enumerate(CLASSES)}
    overlay = img.copy()
    for name, m in zip(det.names, det.masks):
        overlay[m] = color_of[name]
    out = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    for name, m, box in zip(det.names, det.masks, det.boxes):
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color_of[name], thick, cv2.LINE_AA)
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), color_of[name], max(1, thick // 2))
    for name, score, box in zip(det.names, det.scores, det.boxes):
        color = color_of[name]
        text = f"{ES[name]} ({name}) {score:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        x, y = int(box[0]), int(box[1])
        ty, tx = max(th + base + 2, y), min(max(0, x), max(0, w - tw - 4))
        cv2.rectangle(out, (tx, ty - th - base - 4), (tx + tw + 4, ty), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        cv2.putText(out, text, (tx + 2, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, font,
                    (0, 0, 0) if lum > 140 else (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_a")
    ap.add_argument("photo_b")
    ap.add_argument("--threshold", type=float, default=DEFAULT_PART_THRESHOLD)
    args = ap.parse_args(argv)

    images = {}
    for side, path in (("A", args.photo_a), ("B", args.photo_b)):
        images[side] = (Path(path), *load_image(path))
    target = min(max(img.shape[:2]) for _, img, _ in images.values())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, categories = load_checkpoint(str(CHECKPOINT), device)

    for side, (path, img, info) in images.items():
        img, step = limit_long_side(img, target)
        det = detect(model, categories, img, device, args.threshold)
        stem = f"partes_modelo_{path.stem}"
        cv2.imwrite(str(OUT / f"{stem}_original.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / f"{stem}_mascaras.jpg"), draw(img, det), [cv2.IMWRITE_JPEG_QUALITY, 92])
        h, w = img.shape[:2]
        doc = {
            "imagen": path.name,
            "modelo": "car_parts/v3_mix (Mask R-CNN, 10 clases, Roboflow + HITL)",
            "umbral_confianza": args.threshold,
            "tamano_original": [info.width, info.height],
            "tamano_analizado": [w, h],
            "igualar_tamano_par": step,
            "como_leer_este_archivo": {
                "partes": "Una entrada por parte que el modelo detectó con confianza >= umbral.",
                "clase_parte": "Una de las 10 clases finales; izquierda/derecha y delantera/trasera "
                               "no se distinguen por nombre.",
                "confianza": "Probabilidad que da el modelo (0 a 1).",
                "bbox": "Caja [x1, y1, x2, y2] en píxeles de la imagen analizada (esquinas, no "
                        "x, y, ancho, alto como en COCO).",
                "area_px": "Píxeles de la máscara.",
            },
            "partes": [{"id": f"{side}-p{i + 1:02d}", "clase_parte": n, "nombre_es": ES[n],
                        "confianza": round(float(s), 3),
                        "bbox": [round(float(v), 1) for v in b], "area_px": int(m.sum())}
                       for i, (n, s, b, m) in enumerate(zip(det.names, det.scores, det.boxes, det.masks))],
        }
        with open(OUT / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        print(stem, f"{w}x{h}", [(n, round(float(s), 2)) for n, s in zip(det.names, det.scores)])


if __name__ == "__main__":
    main()
