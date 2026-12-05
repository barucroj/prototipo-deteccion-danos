"""Daños de Humans in the Loop (Supervisely) -> COCO, divididos como las partes de HITL.

La descarga nombra las carpetas al revés: las 814 imágenes de **daños** están en
``Car parts dataset/File1`` (8 clases de daño) y las 998 de partes en
``Car damages dataset/File1``. 441 imágenes de daños son copias idénticas (mismo
nombre) de imágenes de partes, así que el split de daños se ata al de partes
(``data/raw/hitl_parts_coco/splits.json``):

1. Una imagen que también está en partes conserva su split de partes.
2. Las imágenes del mismo vehículo (:data:`SAME_VEHICLE`, SIFT >= 15 inliers en
   las 15 imágenes más parecidas, confirmado a simple vista el 2026-11-28; más
   los pares de partes de ``grupos_mismo_vehiculo.json``) forman un grupo y
   comparten split. Un grupo con una imagen de partes toma el split de esa imagen.
3. Los grupos restantes se barajan (``seed``) y llenan val y test hasta el 10 %
   de las 814 imágenes cada uno; el resto va a train.

La conversión reutiliza :func:`src.m2_parts.hitl_dataset.convert` (la corrección
de puertas no toca clases de daño); solo se renombra la supercategoría.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from typing import Dict, Iterable, Mapping, Tuple

from src.m2_parts.hitl_dataset import convert, list_images

BASE = os.path.join("data", "raw", "Car parts and car damages dataset")
DEFAULT_ROOT = os.path.join(BASE, "Car parts dataset")       # los DAÑOS
PARTS_SPLITS = os.path.join("data", "raw", "hitl_parts_coco", "splits.json")
PARTS_GROUPS = os.path.join("data", "raw", "hitl_parts_coco", "grupos_mismo_vehiculo.json")
DEFAULT_OUTPUT = os.path.join("data", "raw", "hitl_damages_coco")
FRACTIONS = (0.8, 0.1, 0.1)

#: Mismo vehículo, con al menos una imagen solo de daños (confirmado a simple vista).
SAME_VEHICLE: Tuple[Tuple[str, str], ...] = (
    ("Car damages 628.png", "Car damages 645.png"),
    ("Car damages 1689.png", "Car damages 204.png"),
    ("Car damages 1180.png", "Car damages 495.png"),
    ("Car damages 474.png", "Car damages 482.png"),
    ("Car damages 481.png", "Car damages 488.png"),
    ("Car damages 483.png", "Car damages 493.png"),
    ("Car damages 271.png", "Car damages 419.png"),
    ("Car damages 1455.png", "Car damages 451.png"),
    ("Car damages 1104.png", "Car damages 933.png"),
)


def groups_of(images: Iterable[str], pairs: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """``{imagen: id de grupo}`` (union-find sobre ``pairs``; id = el nombre menor)."""
    parent: Dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {img: find(img) for img in images}


def assign(images, parts_split: Mapping[str, str], pairs, seed: int = 0,
           fractions=FRACTIONS) -> Dict[str, str]:
    """``{imagen de daño: split}`` según las reglas del docstring del módulo."""
    images = sorted(images)
    groups = groups_of(set(images) | set(parts_split), pairs)
    members: Dict[str, list] = {}
    for img in images:
        members.setdefault(groups[img], []).append(img)
    fixed: Dict[str, str] = {}
    for img, split in parts_split.items():
        g = groups[img]
        if g in members:
            if fixed.setdefault(g, split) != split:
                raise ValueError(f"group {g} has parts images in {fixed[g]} and {split}")
    split_of = {g: fixed[g] for g in members if g in fixed}
    count = Counter()
    for g, s in split_of.items():
        count[s] += len(members[g])
    target = {"val": round(fractions[1] * len(images)), "test": round(fractions[2] * len(images))}
    free = sorted(g for g in members if g not in split_of)
    random.Random(seed).shuffle(free)
    for g in free:
        s = next((s for s in ("val", "test") if count[s] + len(members[g]) <= target[s]), "train")
        split_of[g] = s
        count[s] += len(members[g])
    return {img: split_of[groups[img]] for img in images}


def main(argv=None):
    p = argparse.ArgumentParser(description="Split and convert the HITL damage images to COCO.")
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    with open(PARTS_SPLITS, encoding="utf-8") as f:
        parts_split = json.load(f)
    with open(PARTS_GROUPS, encoding="utf-8") as f:
        parts_pairs = [(q["a"], q["b"]) for q in json.load(f)["pares"]]
    images = list_images(args.root)
    pairs = list(parts_pairs) + list(SAME_VEHICLE)
    split_of = assign(images, parts_split, pairs, seed=args.seed)

    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "splits.json"), "w", encoding="utf-8") as f:
        json.dump(split_of, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.output, "grupos_mismo_vehiculo.json"), "w", encoding="utf-8") as f:
        json.dump({"criterio": "mismo vehiculo, SIFT >= 15 inliers confirmado a ojo (2026-11-28) "
                               "+ pares de hitl_parts_coco",
                   "pares": [{"a": a, "b": b} for a, b in SAME_VEHICLE]}, f, indent=1, ensure_ascii=False)
    summary = {}
    for split in ("train", "val", "test"):
        names = [n for n, s in split_of.items() if s == split]
        coco, stats = convert(args.root, names, door_fix=False)
        for c in coco["categories"]:
            c["supercategory"] = "damage"
        with open(os.path.join(args.output, f"instances_{split}.json"), "w", encoding="utf-8") as f:
            json.dump(coco, f)
        names_by_id = {c["id"]: c["name"] for c in coco["categories"]}
        summary[split] = {
            "images": len(coco["images"]), "annotations": len(coco["annotations"]),
            "shared_with_parts": sum(n in parts_split for n in names),
            "per_class": dict(sorted(Counter(names_by_id[a["category_id"]] for a in coco["annotations"]).items())),
            **stats,
        }
    with open(os.path.join(args.output, "resumen_conversion.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({s: {k: v for k, v in d.items() if k in ("images", "annotations", "shared_with_parts",
                                                              "per_class", "images_without_objects")}
                      for s, d in summary.items()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
