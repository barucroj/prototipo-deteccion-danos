"""Run M1 alone on a folder of pairs ``<pair>_A.jpg`` / ``<pair>_B.jpg`` and save what it produces.

Usage::

    python scripts/run_m1.py --input data/raw/own-data/batch3/images --output data/processed/m1_runs/batch3
    python scripts/run_m1.py --input ... --output ... --config training   # what M2/M3 are retrained with
    python scripts/run_m1.py --input ... --output ... --session           # first 8 pairs as the shots I1-I3, D1-D3, F, T

Output: ``<pair>_A.jpg`` / ``_B.jpg`` (detector input), ``<pair>_A_mask.png``
(vehicle mask), ``m1.json`` (metadata, warnings and rejections per photo) and
``contact_sheet.jpg``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import warnings
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.m1_preprocessing.pipeline import INFERENCE_CONFIG, TRAINING_CONFIG, preprocess_file  # noqa: E402
from src.m1_preprocessing.session import SHOTS  # noqa: E402
from src.m1_preprocessing.validation import ImageValidationError  # noqa: E402

PAIR = re.compile(r"^(.+)_([AB])\.(?:jpe?g|png)$", re.IGNORECASE)


def find_pairs(folder):
    pairs = defaultdict(dict)
    for name in sorted(os.listdir(folder)):
        m = PAIR.match(name)
        if m:
            pairs[m.group(1)][m.group(2).upper()] = os.path.join(folder, name)
    return {k: v for k, v in pairs.items() if "A" in v and "B" in v}


def contact_sheet(paths, out_path, cell=360, cols=8):
    tiles = []
    for p in paths:
        img = cv2.imread(p)
        s = cell / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        canvas = np.full((cell, cell, 3), 255, np.uint8)
        y, x = (cell - img.shape[0]) // 2, (cell - img.shape[1]) // 2
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
        cv2.putText(canvas, os.path.basename(p)[:40], (4, cell - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(canvas)
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.full((cell, cell, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out_path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", choices=["inference", "training"], default="inference")
    ap.add_argument("--session", action="store_true",
                    help="treat the first pairs as the session shots (I1-I3, D1-D3, F, T) and enforce their orientation")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    config = INFERENCE_CONFIG if args.config == "inference" else TRAINING_CONFIG
    os.makedirs(args.output, exist_ok=True)

    pairs = find_pairs(args.input)
    names = list(pairs)
    expected = {}
    if args.session:
        names = names[:len(SHOTS)]
        expected = {name: shot["orientacion"] for name, shot in zip(names, SHOTS)}

    report, outputs = {}, []
    for name in names:
        entry, reference = {}, None
        start = time.perf_counter()
        for side in ("A", "B"):
            try:
                pre = preprocess_file(pairs[name][side], config, orientation=expected.get(name),
                                      reference=reference, label=f"Foto {side}")
            except ImageValidationError as error:
                entry[side] = {"estado": "rechazada", "codigo": error.code, "motivo": str(error)}
                break
            reference = pre.reference
            out = os.path.join(args.output, f"{name}_{side}.jpg")
            cv2.imwrite(out, pre.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            outputs.append(out)
            if pre.mask is not None:
                cv2.imwrite(os.path.join(args.output, f"{name}_{side}_mask.png"), pre.mask)
            entry[side] = {"estado": "ok_con_advertencias" if pre.metadata.get("advertencias") else "ok",
                           "m1": pre.metadata}
        entry["segundos"] = round(time.perf_counter() - start, 2)
        report[name] = entry
        states = {s: entry[s]["estado"] for s in ("A", "B") if s in entry}
        print(f"{name:32s} {states}  {entry['segundos']}s"
              + (f"  esperado={expected[name]}" if name in expected else ""), flush=True)

    with open(os.path.join(args.output, "m1.json"), "w", encoding="utf-8") as f:
        json.dump({"config": args.config, "sesion": args.session, "pares": report}, f, ensure_ascii=False, indent=2)
    contact_sheet(outputs, os.path.join(args.output, "contact_sheet.jpg"))
    ok = sum(all(e.get(s, {}).get("estado", "").startswith("ok") for s in ("A", "B")) for e in report.values())
    print(f"{ok}/{len(report)} pares procesados -> {args.output}")


if __name__ == "__main__":
    main()
