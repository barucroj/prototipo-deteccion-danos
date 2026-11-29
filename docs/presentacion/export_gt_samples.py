"""Exporta muestras de los datasets con su etiquetado (ground truth), sin correr modelos.

Por imagen escribe en docs/presentacion/:
  <prefijo>_original.jpg   la foto tal cual
  <prefijo>_mascaras.jpg   la foto con máscaras, contornos, cajas y nombre de clase
  <prefijo>.json           la anotación COCO de esa imagen, reducida y explicada
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "presentacion"

ES = {
    # CarDD / propios
    "dent": "golpe", "scratch": "rayón", "crack": "fisura", "glass shatter": "cristal roto",
    "lamp broken": "faro roto", "tire flat": "llanta ponchada",
    "glass_shatter": "cristal roto", "lamp_broken": "faro roto", "tire_flat": "llanta ponchada",
}
PARTS_ES = {
    "bumper": "defensa", "front_bumper": "defensa delantera", "back_bumper": "defensa trasera",
    "door": "puerta", "front_door": "puerta delantera", "back_door": "puerta trasera",
    "fender": "salpicadera", "front_left_fender": "salpicadera", "glass": "cristal",
    "grille": "parrilla", "hood": "cofre", "light": "faro", "headlight": "faro",
    "mirror": "espejo", "trunk": "cajuela", "wheel": "rin", "tire": "llanta",
    "windshield": "parabrisas", "front_glass": "parabrisas", "back_glass": "medallón",
    "tail_light": "calavera", "taillight": "calavera", "roof": "techo",
    "license_plate": "placa", "quarter_panel": "costado trasero", "rocker_panel": "estribo",
    "front_wheel": "rueda delantera", "back_wheel": "rueda trasera",
    "front_window": "ventana delantera", "back_window": "ventana trasera",
    "back_windshield": "medallón",
}

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
           (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
           (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
           (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128)]


OVERRIDE = {}


def spanish(name):
    key = name.strip().lower()
    if key in OVERRIDE:
        return OVERRIDE[key]
    if key in ES:
        return ES[key]
    k2 = key.replace("-", "_").replace(" ", "_")
    for prefix in ("left_", "right_"):
        if k2.startswith(prefix):
            side = "izq." if prefix == "left_" else "der."
            base = k2[len(prefix):]
            return f"{PARTS_ES.get(base, base.replace('_', ' '))} {side}"
    return PARTS_ES.get(k2, name)


def load(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    by_img = defaultdict(list)
    for a in data["annotations"]:
        by_img[a["image_id"]].append(a)
    return data, by_img


def draw(img, anns, cats):
    up = max(1.0, 1280 / max(img.shape[:2]))  # fotos chicas: agrandar solo para que se lean
    if up > 1:
        img = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        anns = [dict(a, segmentation=[[v * up for v in p] for p in a["segmentation"]],
                     bbox=[v * up for v in a["bbox"]]) for a in anns]
    h, w = img.shape[:2]
    scale = max(h, w) / 1000.0
    thick = max(2, int(round(3 * scale)))
    font = max(0.5, 0.7 * scale)
    overlay = img.copy()
    cat_ids = sorted({a["category_id"] for a in anns})
    color_of = {c: PALETTE[i % len(PALETTE)][::-1] for i, c in enumerate(cat_ids)}  # RGB→BGR
    for a in anns:
        color = color_of[a["category_id"]]
        for poly in a["segmentation"]:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
    out = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    labels = []
    for a in anns:
        color = color_of[a["category_id"]]
        for poly in a["segmentation"]:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2).round().astype(np.int32)
            cv2.polylines(out, [pts], True, color, thick, cv2.LINE_AA)
        x, y, bw, bh = a["bbox"]
        cv2.rectangle(out, (int(x), int(y)), (int(x + bw), int(y + bh)), color, max(1, thick // 2))
        labels.append((a, color, int(x), int(y)))
    for a, color, x, y in labels:  # etiquetas al final para que no queden tapadas
        name = cats[a["category_id"]]
        text = f"{spanish(name)} ({name})" if spanish(name) != name else name
        dano = (a.get("attributes") or {}).get("dano_id")
        if dano not in (None, ""):
            text += f" #{dano}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        ty = max(th + base + 2, y)
        tx = min(max(0, x), max(0, w - tw - 4))
        cv2.rectangle(out, (tx, ty - th - base - 4), (tx + tw + 4, ty), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        cv2.putText(out, text, (tx + 2, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, font,
                    (0, 0, 0) if lum > 140 else (255, 255, 255), max(1, thick - 1), cv2.LINE_AA)
    return out


EXPLICACION = {
    "que_es": "Ejemplo real de anotación en formato COCO (Common Objects in Context) para "
              "segmentación de instancias. El archivo original del dataset tiene tres listas: "
              "'images', 'categories' y 'annotations'; aquí solo aparecen las entradas de esta imagen.",
    "images": "Una entrada por foto: id numérico, nombre del archivo y tamaño en píxeles.",
    "categories": "Catálogo de clases: cada clase tiene un id y un nombre. Las anotaciones "
                  "usan el id, no el nombre.",
    "annotations": "Un objeto etiquetado (una instancia) por entrada. 'image_id' dice en qué foto "
                   "está y 'category_id' qué clase es.",
    "segmentation": "La máscara como polígono: lista plana [x1, y1, x2, y2, ...] en píxeles, con el "
                    "origen (0, 0) en la esquina superior izquierda. Puede haber varios polígonos si "
                    "el objeto queda partido en piezas.",
    "bbox": "Caja que encierra al objeto: [x, y, ancho, alto], con (x, y) la esquina superior "
            "izquierda.",
    "area": "Área de la máscara en píxeles cuadrados.",
    "iscrowd": "0 = un objeto individual descrito con polígono (todos los de este proyecto).",
    "attributes": "Datos extra que agrega CVAT (solo en los pares propios). 'dano_id' liga el mismo "
                  "daño en la foto A (antes) y la B (después): si aparece en las dos es "
                  "preexistente; si solo está en B, es nuevo.",
}


def export(prefix, dataset_name, descripcion, data, by_img, img_id, img_path, cats):
    info = next(i for i in data["images"] if i["id"] == img_id)
    anns = by_img[img_id]
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(img_path)
    cv2.imwrite(str(OUT / f"{prefix}_original.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(OUT / f"{prefix}_mascaras.jpg"), draw(img, anns, cats),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    used = sorted({a["category_id"] for a in anns})
    has_attr = any(a.get("attributes") for a in anns)
    doc = {
        "dataset": dataset_name,
        "descripcion_dataset": descripcion,
        "como_leer_este_archivo": {k: v for k, v in EXPLICACION.items()
                                   if k != "attributes" or has_attr},
        "images": [{"id": info["id"], "file_name": info["file_name"],
                    "width": info["width"], "height": info["height"]}],
        "categories": [{"id": c, "name": cats[c], "nombre_es": spanish(cats[c])} for c in used],
        "annotations": [],
        "resumen": {
            "objetos_etiquetados": len(anns),
            "por_clase": {spanish(cats[c]): sum(a["category_id"] == c for a in anns) for c in used},
            "imagen_original": f"{prefix}_original.jpg",
            "imagen_con_mascaras": f"{prefix}_mascaras.jpg",
        },
    }
    for a in anns:
        entry = {
            "id": a["id"], "image_id": a["image_id"], "category_id": a["category_id"],
            "clase (ayuda, no es parte de COCO)": f"{cats[a['category_id']]} = {spanish(cats[a['category_id']])}",
            "segmentation": [[round(float(v), 1) for v in poly] for poly in a["segmentation"]],
            "puntos_del_poligono (ayuda)": [len(p) // 2 for p in a["segmentation"]],
            "bbox": [round(float(v), 1) for v in a["bbox"]],
            "area": round(float(a["area"]), 1),
            "iscrowd": a.get("iscrowd", 0),
        }
        if a.get("attributes"):
            entry["attributes"] = {k: v for k, v in a["attributes"].items() if k != "occluded"}
        doc["annotations"].append(entry)
    with open(OUT / f"{prefix}.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return f"{prefix}: {info['file_name']} ({len(anns)} objetos)"


def polygons_only(anns):
    return all(isinstance(a["segmentation"], list) and a["segmentation"] for a in anns)


def pick_cover(data, by_img, k, rng, min_anns=2, max_anns=8):
    """Imágenes que juntas cubren el mayor número de clases (avaricioso)."""
    ids = [i["id"] for i in data["images"]
           if min_anns <= len(by_img[i["id"]]) <= max_anns and polygons_only(by_img[i["id"]])]
    rng.shuffle(ids)
    covered, chosen = set(), []
    for _ in range(k):
        best = max(ids, key=lambda i: (len({a["category_id"] for a in by_img[i]} - covered),
                                       len({a["category_id"] for a in by_img[i]})))
        chosen.append(best)
        ids.remove(best)
        covered |= {a["category_id"] for a in by_img[best]}
    return chosen


def pick_rich(data, by_img, k, rng):
    """Imágenes al azar entre el 25 % con más objetos etiquetados."""
    ids = [i["id"] for i in data["images"] if by_img[i["id"]] and polygons_only(by_img[i["id"]])]
    ids.sort(key=lambda i: len(by_img[i]), reverse=True)
    top = ids[: max(k, len(ids) // 4)]
    return rng.sample(top, k)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    log = []

    # 1. CarDD (daños)
    base = RAW / "CarDD_release" / "CarDD_release" / "CarDD_COCO"
    data, by_img = load(base / "annotations" / "instances_test2017.json")
    cats = {c["id"]: c["name"] for c in data["categories"]}
    names = {i["id"]: i["file_name"] for i in data["images"]}
    for n, iid in enumerate(pick_cover(data, by_img, 4, rng), 1):
        log.append(export(f"danos_cardd_{n:02d}", "CarDD (split test)",
                          "Daños vehiculares, 6 clases; entrena a M3.", data, by_img, iid,
                          base / "test2017" / names[iid], cats))

    # 2. Roboflow Car-Parts (partes, 47 clases originales)
    # En Roboflow "windshield" son los limpiaparabrisas y "front_glass" el parabrisas.
    OVERRIDE.update({"windshield": "limpiaparabrisas", "front_glass": "parabrisas"})
    base = RAW / "Car parts coco-segmentation"
    data, by_img = load(base / "test" / "_annotations.coco.json")
    cats = {c["id"]: c["name"] for c in data["categories"]}
    names = {i["id"]: i["file_name"] for i in data["images"]}
    for n, iid in enumerate(pick_rich(data, by_img, 3, rng), 1):
        log.append(export(f"partes_roboflow_{n:02d}", "Roboflow Car-Parts (split test)",
                          "Partes del coche, 47 clases originales (izq./der. separadas); "
                          "entrena a M2.", data, by_img, iid, base / "test" / names[iid], cats))

    OVERRIDE.clear()

    # 3. HITL (partes, ya convertido a COCO)
    data, by_img = load(RAW / "hitl_parts_coco" / "instances_test.json")
    cats = {c["id"]: c["name"] for c in data["categories"]}
    names = {i["id"]: i["file_name"] for i in data["images"]}
    img_dir = RAW / "Car parts and car damages dataset" / "Car damages dataset" / "File1" / "img"
    for n, iid in enumerate(pick_rich(data, by_img, 3, rng), 1):
        log.append(export(f"partes_hitl_{n:02d}", "Humans in the Loop - Car parts (split test)",
                          "Partes de coches siniestrados, 21 clases; convertido de Supervisely a "
                          "COCO (puerta sin ventana ni marco). Entrena a M2 junto con Roboflow.",
                          data, by_img, iid, img_dir / names[iid], cats))

    # 4. Carparts-Seg (partes, solo prueba externa)
    data, by_img = load(RAW / "carparts_seg" / "annotations" / "instances_test.json")
    cats = {c["id"]: c["name"] for c in data["categories"]}
    names = {i["id"]: i["file_name"] for i in data["images"]}
    for n, iid in enumerate(pick_rich(data, by_img, 2, rng), 1):
        log.append(export(f"partes_carparts_seg_{n:02d}", "Carparts-Seg (split test)",
                          "Partes del coche, 23 clases, 640x640; solo se usa como prueba externa.",
                          data, by_img, iid, RAW / "carparts_seg" / "images" / "test" / names[iid],
                          cats))

    # 5. Pares A/B propios (CVAT), uno con daño preexistente y uno con daño nuevo
    base = RAW / "own-data" / "batch_final"
    data, by_img = load(base / "annotations" / "instances_images.json")
    cats = {c["id"]: c["name"] for c in data["categories"]}
    by_name = {i["file_name"]: i["id"] for i in data["images"]}

    def ids_of(iid):
        return {(a.get("attributes") or {}).get("dano_id") for a in by_img[iid]} - {None, ""}

    pairs = sorted({n.rsplit("_", 1)[0] for n in by_name})
    pre, new = [], []
    for p in pairs:
        a, b = by_name.get(f"{p}_A.jpg"), by_name.get(f"{p}_B.jpg")
        if a is None or b is None or not by_img[b]:
            continue
        if not polygons_only(by_img[a] + by_img[b]):
            continue
        shared = ids_of(a) & ids_of(b)
        only_b = [x for x in by_img[b]
                  if (x.get("attributes") or {}).get("dano_id") in (None, "")
                  or x["attributes"]["dano_id"] not in ids_of(a)]
        if shared and only_b:
            pre.insert(0, p)  # pares con los dos casos primero
        elif shared:
            pre.append(p)
        elif only_b and "_b3-" in p:
            new.append(p)
    chosen = [rng.choice(pre[:3])] + [rng.choice(new)]
    for n, p in enumerate(chosen, 1):
        for side in ("A", "B"):
            iid = by_name[f"{p}_{side}.jpg"]
            log.append(export(f"par_propio_{n:02d}_{side}",
                              "Pares A/B propios (batch_final, etiquetados en CVAT)",
                              "Misma vista antes (A) y después (B) de la renta; 6 clases de "
                              "daño como CarDD. Sirve para evaluar el sistema completo (M4).",
                              data, by_img, iid, base / "images" / f"{p}_{side}.jpg", cats))

    print("\n".join(log))


if __name__ == "__main__":
    main()
