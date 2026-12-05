"""Preprocess every training dataset with M1 v2 into ``data/processed/{partes,danos}``.

Each image goes through :data:`src.m1_preprocessing.pipeline.TRAINING_CONFIG`
(white balance, gamma if dark, Full HD in "full" framing, denoise if dark,
CLAHE; no vehicle mask nor background removal). The output size follows the
photo: portrait -> 1080x1920, landscape -> 1920x1080, square -> 1080x1080.

Output layout (the partitions are the ones each dataset already defines)::

    data/processed/partes/
        train/img/                  every image of the partition (both sources)
        train/annotations/roboflow.json
        train/annotations/hitl.json
        train/annotations/mix_10clases.json               Roboflow + HITL, 10 final classes
        train/annotations/mix_10clases_solo_roboflow.json  its Roboflow-only train
        val/...   test/...
        no-partition/img/           images of a source folder that no partition lists
        no-partition/annotations/<source>.json   (images only, no annotations)
        manifest.json  resumen.json
    data/processed/danos/
        train/img/   train/annotations/cardd.json   train/annotations/hitl.json
        val/...   test/...   no-partition/...

In the JSONs ``file_name`` is the bare file name inside ``img/``. Boxes,
polygons and areas are moved with the same affine matrix as the image ("full"
framing: nothing is cut, no annotation is lost). Category ids and names are
kept as in the source; the class mapping CarDD <-> HITL damages is a later step.

Notes:

* The two HITL image folders are swapped in the download; the folder of each
  HITL annotation file is chosen as the one holding all of its images, so the
  script keeps working after renaming them.
* Images are read as stored, **without** the EXIF rotation, like
  ``CocoDetectionDataset``: the annotations are in those pixels.
* No image is rejected for being small (training data); ``resumen.json``
  counts the ones enlarged more than x2.
* It can be stopped and resumed: images already in ``manifest.json`` are skipped.

Usage (from the project root)::

    venv_cuda\\Scripts\\python scripts\\preprocess_training_data.py
    venv_cuda\\Scripts\\python scripts\\preprocess_training_data.py --only danos --workers 6
    venv_cuda\\Scripts\\python scripts\\preprocess_training_data.py --limit 10 --out data\\processed\\prueba_m1v2 --preview 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.m1_preprocessing.full_hd import MAX_UPSCALE  # noqa: E402
from src.m1_preprocessing.torch_transform import VARIANTS  # noqa: E402

PARTITIONS = ("train", "val", "test")
NO_PARTITION = "no-partition"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
HITL_DIRS = [os.path.join("Car parts and car damages dataset", "Car parts dataset", "File1", "img"),
             os.path.join("Car parts and car damages dataset", "Car damages dataset", "File1", "img")]
ROBOFLOW = "Car parts coco-segmentation"
CARDD = os.path.join("CarDD_release", "CarDD_release", "CarDD_COCO")


@dataclass
class Source:
    """One annotation set of a group.

    Args:
        name: Output JSON name (``<name>.json``).
        files: partition -> annotation file relative to the raw root.
        images: partition -> images folder relative to the raw root; ``None``
            = resolve among :data:`HITL_DIRS`; ``""`` = ``file_name`` is
            already relative to the raw root.
        derived: Only reuses images of the other sources of the group (no
            ``no-partition`` scan of its own).
    """

    name: str
    files: Dict[str, str]
    images: Dict[str, Optional[str]]
    derived: bool = False


GROUPS: Dict[str, List[Source]] = {
    "partes": [
        Source("roboflow",
               {p: os.path.join(ROBOFLOW, s, "_annotations.coco.json") for p, s in
                (("train", "train"), ("val", "valid"), ("test", "test"))},
               {p: os.path.join(ROBOFLOW, s) for p, s in (("train", "train"), ("val", "valid"), ("test", "test"))}),
        Source("hitl", {p: os.path.join("hitl_parts_coco", f"instances_{p}.json") for p in PARTITIONS},
               {p: None for p in PARTITIONS}),
        Source("mix_10clases", {p: os.path.join("parts_mix_coco", f"instances_{p}.json") for p in PARTITIONS},
               {p: "" for p in PARTITIONS}, derived=True),
        Source("mix_10clases_solo_roboflow", {"train": os.path.join("parts_mix_coco", "instances_train_roboflow.json")},
               {"train": ""}, derived=True),
    ],
    "danos": [
        Source("cardd", {p: os.path.join(CARDD, "annotations", f"instances_{p}2017.json") for p in PARTITIONS},
               {p: os.path.join(CARDD, f"{p}2017") for p in PARTITIONS}),
        Source("hitl", {p: os.path.join("hitl_damages_coco", f"instances_{p}.json") for p in PARTITIONS},
               {p: None for p in PARTITIONS}),
    ],
}


# --------------------------------------------------------------------------- images
def _process_one(job):
    """Worker: one image. Returns ``(raw_rel, record)``; the record has ``error`` on failure."""
    raw_rel, raw_root, dst, variant = job
    cv2.setNumThreads(1)
    from src.m1_preprocessing.pipeline import run_m1

    try:
        with Image.open(os.path.join(raw_root, raw_rel)) as im:  # no EXIF rotation: annotations are in stored pixels
            rgb = np.asarray(im.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        h, w = bgr.shape[:2]
        out = run_m1(bgr, VARIANTS[variant])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ext = os.path.splitext(dst)[1].lower()
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
        ok, buf = cv2.imencode(ext, out.image, params)
        if not ok:
            raise RuntimeError("cv2.imencode falló")
        buf.tofile(dst)  # tofile: works with non-ASCII paths on Windows
        fhd = out.full_hd
        return raw_rel, {"salida": dst, "tam_original": [w, h], "tam_salida": fhd["tam_salida"],
                         "orientacion": fhd["orientacion"], "escala": fhd["escala"],
                         "afin_original_a_salida": fhd["afin_original_a_salida"],
                         "pasos": [s["nombre"] for s in out.steps]}
    except Exception as error:  # noqa: BLE001 - reported per image, the run goes on
        return raw_rel, {"error": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------- annotations
def _transform_coco(coco: dict, raw_rel_of: Dict[int, str], manifest: dict) -> tuple:
    """Bare file names, new sizes, boxes, polygons and areas. Returns ``(coco, dropped_file_names)``."""
    keep, dropped, matrix_of = [], [], {}
    for img in coco["images"]:
        rec = manifest.get(raw_rel_of[img["id"]])
        if rec is None or "error" in rec:
            dropped.append(img["file_name"])
            continue
        img = dict(img)
        img["file_name"] = os.path.basename(img["file_name"])
        img["width"], img["height"] = rec["tam_salida"]
        keep.append(img)
        matrix_of[img["id"]] = np.array(rec["afin_original_a_salida"], np.float64)
    annotations = []
    for ann in coco.get("annotations", []):
        m = matrix_of.get(ann["image_id"])
        if m is None:
            continue
        s, ox, oy = m[0, 0], m[0, 2], m[1, 2]
        ann = dict(ann)
        x, y, w, h = ann["bbox"]
        ann["bbox"] = [round(x * s + ox, 2), round(y * s + oy, 2), round(w * s, 2), round(h * s, 2)]
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            ann["segmentation"] = [[round(v * s + (ox if i % 2 == 0 else oy), 2) for i, v in enumerate(poly)]
                                   for poly in seg]
        elif isinstance(seg, dict):
            raise ValueError("segmentación RLE no soportada (no hay ninguna en los datos actuales)")
        if "area" in ann:
            ann["area"] = round(ann["area"] * s * s, 2)
        annotations.append(ann)
    out = dict(coco)
    out["images"], out["annotations"] = keep, annotations
    info = out.get("info") if isinstance(out.get("info"), dict) else {}
    out["info"] = {**info, "preprocesamiento": "M1 v2 (scripts/preprocess_training_data.py)"}
    return out, dropped


def _resolve_hitl_dir(raw_root: str, names: list) -> str:
    candidates = [d for d in HITL_DIRS if all(os.path.exists(os.path.join(raw_root, d, n)) for n in names)]
    if len(candidates) != 1:
        raise SystemExit(f"No se pudo decidir la carpeta de imágenes HITL (candidatas válidas: {candidates})")
    return candidates[0]


def _preview(coco: dict, img_dir: str, dst_dir: str, n: int):
    """Draw the transformed polygons and boxes on ``n`` processed images, to check them by eye."""
    os.makedirs(dst_dir, exist_ok=True)
    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)
    for img in coco["images"][:n]:
        canvas = cv2.imdecode(np.fromfile(os.path.join(img_dir, img["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        t = max(2, round(max(canvas.shape[:2]) / 600))
        for ann in by_image[img["id"]]:
            for poly in ann.get("segmentation") or []:
                pts = np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)
                cv2.polylines(canvas, [pts], True, (0, 255, 255), t)
            x, y, w, h = ann["bbox"]
            cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), t)
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
        buf.tofile(os.path.join(dst_dir, os.path.splitext(img["file_name"])[0] + ".jpg"))


def _save_json(path, data, indent=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- group
def run_group(group: str, sources: List[Source], raw_root: str, out_root: str, args) -> dict:
    group_dir = os.path.join(out_root, group)
    manifest_path = os.path.join(group_dir, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path) and not args.overwrite:
        with open(manifest_path, encoding="utf-8") as f:
            previous = json.load(f)
        if previous.get("variante") != args.variant:
            raise SystemExit(f"{group_dir} se hizo con la variante {previous.get('variante')}; usa --overwrite")
        manifest = previous.get("imagenes", {})

    # 1. Load every annotation file and decide where each raw image goes.
    print(f"\n=== {group} ===")
    loaded = []            # (source, partition, coco, {image_id: raw_rel})
    dest = {}              # raw_rel -> (partition, output path)
    listed = defaultdict(set)  # images folder -> file names listed by some partition
    own_folders = defaultdict(set)  # source name -> its images folders
    for src in sources:
        for partition, ann_rel in src.files.items():
            with open(os.path.join(raw_root, ann_rel), encoding="utf-8") as f:
                coco = json.load(f)
            images_rel = src.images[partition]
            if images_rel is None:  # decided with every image of the file, before --limit
                images_rel = _resolve_hitl_dir(raw_root, [i["file_name"] for i in coco["images"]])
            for img in coco["images"]:
                raw_rel = os.path.normpath(os.path.join(images_rel, img["file_name"]))
                listed[os.path.dirname(raw_rel)].add(os.path.basename(raw_rel))
                if not src.derived:
                    own_folders[src.name].add(os.path.dirname(raw_rel))
            if args.limit:
                coco["images"] = coco["images"][:args.limit]
            raw_rel_of = {}
            for img in coco["images"]:
                raw_rel = os.path.normpath(os.path.join(images_rel, img["file_name"]))
                raw_rel_of[img["id"]] = raw_rel
                out_path = os.path.join(group_dir, partition, "img", os.path.basename(raw_rel))
                if raw_rel in dest and dest[raw_rel] != (partition, out_path):
                    raise SystemExit(f"{raw_rel} aparece en dos particiones: {dest[raw_rel][0]} y {partition}")
                dest[raw_rel] = (partition, out_path)
            loaded.append((src, partition, coco, raw_rel_of))
            print(f"  {src.name:28s} {partition:5s} {len(coco['images']):5d} imágenes  ({ann_rel})")

    # Images of a source folder that no partition lists -> no-partition (skipped with --limit).
    unlisted = defaultdict(list)  # source name -> raw_rels
    if not args.limit:
        for name, folders in own_folders.items():
            for folder in sorted(folders):
                for file_name in sorted(os.listdir(os.path.join(raw_root, folder))):
                    if file_name.lower().endswith(IMAGE_EXTENSIONS) and file_name not in listed[folder]:
                        raw_rel = os.path.normpath(os.path.join(folder, file_name))
                        dest[raw_rel] = (NO_PARTITION, os.path.join(group_dir, NO_PARTITION, "img", file_name))
                        unlisted[name].append(raw_rel)

    # Two different raw images may not land on the same output file.
    by_output = defaultdict(set)
    for raw_rel, (_, out_path) in dest.items():
        by_output[os.path.normcase(out_path)].add(raw_rel)
    clashes = {k: v for k, v in by_output.items() if len(v) > 1}
    if clashes:
        raise SystemExit(f"Nombres repetidos dentro de una partición: {list(clashes.items())[:3]}")

    # 2. Images (in parallel, once each).
    todo = [(raw_rel, raw_root, out_path, args.variant) for raw_rel, (_, out_path) in dest.items()
            if raw_rel not in manifest or "error" in manifest[raw_rel] or not os.path.exists(out_path)]
    print(f"  {len(todo)} imágenes por procesar ({len(dest) - len(todo)} ya hechas), {args.workers} procesos")
    start, done = time.time(), 0
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(_process_one, job) for job in todo]):
                raw_rel, record = future.result()
                manifest[raw_rel] = record
                done += 1
                if "error" in record:
                    print(f"  ERROR {raw_rel}: {record['error']}")
                if done % 100 == 0 or done == len(todo):
                    rate = done / max(time.time() - start, 1e-6)
                    print(f"  {done}/{len(todo)}  {rate:.1f} img/s  "
                          f"faltan ~{(len(todo) - done) / max(rate, 1e-6) / 60:.0f} min", flush=True)
                if done % 500 == 0:
                    _save_json(manifest_path, {"variante": args.variant, "imagenes": manifest})
    _save_json(manifest_path, {"variante": args.variant, "imagenes": manifest})

    # 3. Annotation files.
    summary = {}
    for src, partition, coco, raw_rel_of in loaded:
        new, dropped = _transform_coco(coco, raw_rel_of, manifest)
        _save_json(os.path.join(group_dir, partition, "annotations", f"{src.name}.json"), new)
        recs = [manifest[r] for r in raw_rel_of.values() if "error" not in manifest[r]]
        scales = [r["escala"] for r in recs]
        key = f"{partition}/{src.name}"
        summary[key] = {"imagenes": len(new["images"]), "anotaciones": len(new["annotations"]),
                        "orientacion": dict(Counter(r["orientacion"] for r in recs)),
                        "escala_min": min(scales, default=None), "escala_max": max(scales, default=None),
                        "ampliadas_mas_de_x2": sum(s > MAX_UPSCALE for s in scales), "descartadas_por_error": dropped}
        big = summary[key]["ampliadas_mas_de_x2"]
        print(f"  {key:36s} {len(new['images']):5d} img {len(new['annotations']):6d} anot  "
              f"{summary[key]['orientacion']}  escala {min(scales, default=0):.2f}-{max(scales, default=0):.2f}"
              + (f"  {big} ampliadas >x{MAX_UPSCALE:g}" if big else "")
              + (f"  {len(dropped)} DESCARTADAS" if dropped else ""))
        if args.preview and not src.derived:
            _preview(new, os.path.join(group_dir, partition, "img"),
                     os.path.join(group_dir, "_preview", partition, src.name), args.preview)
    for name, raw_rels in unlisted.items():
        ok = [r for r in raw_rels if "error" not in manifest[r]]
        images = [{"id": i + 1, "file_name": os.path.basename(r), "width": manifest[r]["tam_salida"][0],
                   "height": manifest[r]["tam_salida"][1]} for i, r in enumerate(ok)]
        _save_json(os.path.join(group_dir, NO_PARTITION, "annotations", f"{name}.json"),
                   {"images": images, "annotations": [], "categories": []})
        summary[f"{NO_PARTITION}/{name}"] = {"imagenes": len(images)}
        print(f"  {NO_PARTITION}/{name}: {len(images)} imágenes sin partición")
    if not unlisted:
        print(f"  {NO_PARTITION}: vacía (todas las imágenes tienen partición)")
    for partition in PARTITIONS + (NO_PARTITION,):
        for sub in ("img", "annotations"):
            os.makedirs(os.path.join(group_dir, partition, sub), exist_ok=True)
    _save_json(os.path.join(group_dir, "resumen.json"),
               {"variante": args.variant, "config": json.loads(json.dumps(asdict(VARIANTS[args.variant]), default=str)),
                "archivos": summary}, indent=2)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join("data", "raw"), help="raíz de los datos crudos")
    ap.add_argument("--out", default=os.path.join("data", "processed"), help="crea <out>/partes y <out>/danos")
    ap.add_argument("--only", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    ap.add_argument("--variant", default="m1_v2", choices=[v for v in VARIANTS if v.startswith("m1_v2")])
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit", type=int, default=0, help="solo las primeras N imágenes de cada archivo (prueba)")
    ap.add_argument("--preview", type=int, default=0, help="dibuja las anotaciones en N imágenes por archivo")
    ap.add_argument("--overwrite", action="store_true", help="reprocesa aunque ya estén en el manifest")
    args = ap.parse_args(argv)

    raw_root, out_root = os.path.abspath(args.raw), os.path.abspath(args.out)
    start = time.time()
    for group in args.only:
        run_group(group, GROUPS[group], raw_root, out_root, args)
    print(f"\nListo en {(time.time() - start) / 60:.1f} min -> {out_root}")
    print("Para entrenar (ya están preprocesados, no pases --preprocess):\n"
          "  python -m src.m2_parts.train_masks_mix_m1v2\n"
          "  python -m src.m3_damage.detector.train_m1v2")


if __name__ == "__main__":
    main()
