"""Muestra de M1 (sin modelos): la misma foto con y sin remoción de reflejos.

Escribe en docs/presentacion/, por foto:
  m1_<n>_entrada.jpg          archivo tal cual (sin corregir EXIF)
  m1_<n>_sin_reflejos.jpg     salida de M1 como la usa el orquestador (validación, EXIF, metadatos)
  m1_<n>_con_reflejos.jpg     salida de M1 con remoción de reflejos especulares (Shen & Cai)
  m1_<n>_diferencia.jpg       dónde cambió la imagen (más claro = más cambio)
  m1_<n>_comparacion.jpg      las dos salidas lado a lado, con un acercamiento a la zona que más cambió
  m1_<n>_metadatos.json       metadatos que devuelve M1 en cada caso, con explicación
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.m1_preprocessing.pipeline import PreprocessConfig, preprocess_file  # noqa: E402

OUT = ROOT / "docs" / "presentacion"
SAMPLES = [
    # (archivo, validar tamaño, descripción, max_long_side)
    (ROOT / "data/raw/own-data/batch_final/images/p32_b3-tiida-right-back_B.jpg", True,
     "Foto propia (3024x4032), coche rojo brillante al sol. Es la B del par p32: como en el "
     "orquestador, M1 la iguala al tamaño de su foto A (lado largo 1195 px) antes de los pasos ópticos.",
     1195),
    (ROOT / "data/raw/CarDD_release/CarDD_release/CarDD_COCO/test2017/000513.jpg", False,
     "Foto de CarDD (1000 px de lado largo; se omite la validación de tamaño, como en los datasets).", None),
    (ROOT / "data/raw/CarDD_release/CarDD_release/CarDD_COCO/test2017/000023.jpg", False,
     "Foto de CarDD (1000x667), coche blanco con golpe y rayón en la defensa, junto a un muro blanco.",
     None),
]


def label(img, text):
    h, w = img.shape[:2]
    s = max(h, w) / 1200
    font, th = 1.0 * s, max(2, int(2 * s))
    (tw, tth), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, th)
    cv2.rectangle(img, (0, 0), (tw + 20, tth + base + 20), (255, 255, 255), -1)
    cv2.putText(img, text, (10, tth + 10), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), th, cv2.LINE_AA)
    return img


def zoom_box(diff_gray, frac=0.22):
    """Ventana cuadrada centrada en la zona con más cambio."""
    h, w = diff_gray.shape
    side = int(min(h, w) * frac)
    integ = cv2.blur(diff_gray.astype(np.float32), (side, side))
    y, x = np.unravel_index(np.argmax(integ), integ.shape)
    x0 = int(np.clip(x - side // 2, 0, w - side))
    y0 = int(np.clip(y - side // 2, 0, h - side))
    return x0, y0, side


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for n, (path, validate, desc, max_long) in enumerate(SAMPLES, 1):
        if only and str(n) not in only:
            continue
        p = f"m1_{n:02d}"
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        cv2.imwrite(str(OUT / f"{p}_entrada.jpg"), raw, [cv2.IMWRITE_JPEG_QUALITY, 92])

        t = time.perf_counter()
        off = preprocess_file(str(path), PreprocessConfig(specular=False), validate=validate,
                              max_long_side=max_long)
        t_off = time.perf_counter() - t
        t = time.perf_counter()
        on = preprocess_file(str(path), PreprocessConfig(specular=True), validate=validate,
                             max_long_side=max_long)
        t_on = time.perf_counter() - t

        cv2.imwrite(str(OUT / f"{p}_sin_reflejos.jpg"), off.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / f"{p}_con_reflejos.jpg"), on.image, [cv2.IMWRITE_JPEG_QUALITY, 92])

        diff = cv2.absdiff(off.image, on.image).max(axis=2)
        changed = float((diff > 10).mean())
        heat = cv2.applyColorMap(cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(OUT / f"{p}_diferencia.jpg"), heat, [cv2.IMWRITE_JPEG_QUALITY, 92])

        x0, y0, side = zoom_box(diff)
        h, w = off.image.shape[:2]
        tiles = []
        for img, name in ((off.image, "M1 sin remocion de reflejos"), (on.image, "M1 con remocion de reflejos")):
            full = img.copy()
            cv2.rectangle(full, (x0, y0), (x0 + side, y0 + side), (0, 255, 255), max(3, w // 300))
            crop = cv2.resize(img[y0:y0 + side, x0:x0 + side], (w, w), interpolation=cv2.INTER_CUBIC)
            tiles.append(np.vstack([label(full, name), label(crop, "acercamiento")]))
        gap = np.full((tiles[0].shape[0], max(10, w // 80), 3), 255, np.uint8)
        panel = np.hstack([tiles[0], gap, tiles[1]])
        scale = 2400 / max(panel.shape[:2])
        if scale < 1:
            panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{p}_comparacion.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 92])

        doc = {
            "foto": desc,
            "como_leer_este_archivo": {
                "que_hace_M1": "Valida formato (JPG/PNG por contenido) y tamaño (lado menor >= 800 px), "
                               "endereza la foto según su orientación EXIF, aplica los pasos ópticos "
                               "elegidos y devuelve la imagen a su tamaño original (no redimensiona ni "
                               "normaliza: eso lo hace el propio Mask R-CNN).",
                "width_original/height_original": "Tamaño guardado en el archivo.",
                "orientacion_exif": "1 = sin rotar; 6 = la cámara la guardó girada 90°, M1 la endereza.",
                "width/height": "Tamaño de la imagen que sale de M1 (cambia solo con rotación EXIF o al igualar el tamaño del par).",
                "igualar_tamano_par": "Paso del orquestador: la foto más grande del par se reduce al lado largo de la otra; la chica nunca se agranda.",
                "transformaciones": "Pasos aplicados, en orden, con sus parámetros.",
                "reflejos_especulares": "Shen & Cai (2009), 'maximum diffuse chromaticity', con un filtro "
                                        "por brillo para no oscurecer superficies grises o negras.",
            },
            "sin_remocion_de_reflejos (configuración del orquestador)": {
                "metadatos": off.metadata, "segundos_cpu": round(t_off, 3)},
            "con_remocion_de_reflejos": {
                "metadatos": on.metadata, "segundos_cpu": round(t_on, 3),
                "pixeles_que_cambian_mas_de_10_niveles": f"{changed:.1%}"},
            "por_que_esta_apagada_por_defecto": "Medido en test: con damage/v2 la remoción de reflejos baja "
                                                "el box AP 0.085 (IC 95 % [-0.104, -0.064]); con las partes "
                                                "también empeora o no cambia. Por eso el orquestador corre M1 "
                                                "solo con validación, EXIF y metadatos.",
            "archivos": {k: f"{p}_{k}.jpg" for k in
                         ("entrada", "sin_reflejos", "con_reflejos", "diferencia", "comparacion")},
        }
        with open(OUT / f"{p}_metadatos.json", "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
        print(p, path.name, off.metadata["transformaciones"], f"cambio {changed:.1%}",
              f"{t_off:.2f}s / {t_on:.2f}s")


if __name__ == "__main__":
    main()
