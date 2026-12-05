"""Verdad de referencia de un lote A/B etiquetado en CVAT y exportado como COCO 1.0.

Un lote es una carpeta con ``images/`` y ``annotations/instances_images.json``.
Cada imagen se llama ``pNN_<vista>_A.jpg`` o ``pNN_<vista>_B.jpg``; las dos fotos
de un par comparten ``pNN`` y la vista.

Un mismo daño físico lleva el mismo atributo ``dano_id`` en A y B. Su estado
esperado depende de dónde aparece: solo en B es ``nuevo``, en ambas es
``preexistente`` y solo en A es ``no_visible``. Una anotación sin ``dano_id`` es
un daño aparte: ``nuevo`` en B y ``no_visible`` en A.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.m4_comparison.damages import NO_VISIBLE, NUEVO, PREEXISTENTE

IMAGES_SUBDIR = "images"
ANNOTATIONS_FILE = os.path.join("annotations", "instances_images.json")
# La vista excluye separadores de ruta: el nombre se une a ``images/`` y no debe salir de ahí.
PAIR_FILE_PATTERN = re.compile(r"^(p\d+)_([^/\\]+)_([AB])\.(?:jpe?g|png)$", re.IGNORECASE) # r"^(p\d+)_(.+)_([AB])\.(?:jpe?g|png)$"  ./venv_cuda/Scripts/python.exe -m pytest tests/evaluation/test_pair_file_pattern.py -q.
DAMAGE_ID_ATTRIBUTE = "dano_id"


class GroundTruthError(ValueError):
    """El lote no sigue las reglas de nombres o etiquetado."""


@dataclass(frozen=True)
class LabeledDamage:
    """Una anotación: ``bbox`` es ``[x1, y1, x2, y2]`` en píxeles de su imagen."""

    annotation_id: int
    tipo: str
    bbox: Tuple[float, float, float, float]
    dano_id: Optional[int]


@dataclass(frozen=True)
class PhysicalDamage:
    """Un daño real del par, visto en A, en B o en ambas.

    ``index_a`` / ``index_b`` apuntan a :attr:`PairGroundTruth.danos_a` /
    ``danos_b``; ``None`` donde el daño no es visible.
    """

    id: str
    tipo: str
    estado: str
    index_a: Optional[int]
    index_b: Optional[int]


@dataclass
class PairGroundTruth:
    par: str
    vista: str
    path_a: str
    path_b: str
    danos_a: List[LabeledDamage] = field(default_factory=list)
    danos_b: List[LabeledDamage] = field(default_factory=list)
    # (ancho, alto) de cada imagen tal como se etiquetó, del archivo COCO; las cajas
    # están en estos píxeles. ``None`` si se desconoce (no se reescala).
    size_a: Optional[Tuple[int, int]] = None
    size_b: Optional[Tuple[int, int]] = None

    def physical_damages(self) -> List[PhysicalDamage]:
        """Agrupa las anotaciones de A y B en daños reales con su estado esperado."""
        by_id_a = _index_by_damage_id(self.danos_a, f"{self.par} A")
        by_id_b = _index_by_damage_id(self.danos_b, f"{self.par} B")

        result: List[PhysicalDamage] = []
        for i, dano in enumerate(self.danos_b):
            index_a = by_id_a.get(dano.dano_id) if dano.dano_id is not None else None
            if index_a is not None and self.danos_a[index_a].tipo != dano.tipo:
                raise GroundTruthError(f"{self.par}: dano_id {dano.dano_id} tiene otro tipo en A y en B")
            estado = PREEXISTENTE if index_a is not None else NUEVO
            result.append(PhysicalDamage(_physical_id(self.par, dano, "B"), dano.tipo, estado, index_a, i))
        for i, dano in enumerate(self.danos_a):
            if dano.dano_id is None or dano.dano_id not in by_id_b:
                result.append(PhysicalDamage(_physical_id(self.par, dano, "A"), dano.tipo, NO_VISIBLE, i, None))
        return result


def _index_by_damage_id(danos: List[LabeledDamage], where: str) -> Dict[int, int]:
    index: Dict[int, int] = {}
    for i, dano in enumerate(danos):
        if dano.dano_id is None:
            continue
        if dano.dano_id in index:
            raise GroundTruthError(f"{where}: dano_id {dano.dano_id} repetido en la misma imagen")
        index[dano.dano_id] = i
    return index


def _physical_id(par: str, dano: LabeledDamage, side: str) -> str:
    if dano.dano_id is not None:
        return f"{par}-d{dano.dano_id}"
    return f"{par}-{side}{dano.annotation_id}"


def _damage_id(annotation: dict) -> Optional[int]:
    value = annotation.get("attributes", {}).get(DAMAGE_ID_ATTRIBUTE)
    if value in (None, ""):
        return None
    return int(float(value))


def load_batch(batch_dir: str, annotations_path: Optional[str] = None) -> List[PairGroundTruth]:
    """Lee un lote y devuelve sus pares ordenados por nombre.

    Lanza:
        GroundTruthError: un nombre no sigue ``pNN_<vista>_{A,B}``, a un par le
            falta una foto, una imagen del JSON no está en disco o un ``dano_id``
            se repite en una imagen.
    """
    annotations_path = annotations_path or os.path.join(batch_dir, ANNOTATIONS_FILE)
    with open(annotations_path, encoding="utf-8") as handle:
        coco = json.load(handle)

    images_dir = os.path.join(batch_dir, IMAGES_SUBDIR)
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    by_image: Dict[int, List[LabeledDamage]] = defaultdict(list)
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        by_image[ann["image_id"]].append(LabeledDamage(ann["id"], categories[ann["category_id"]],
                                                       (x, y, x + w, y + h), _damage_id(ann)))

    sides: Dict[Tuple[str, str], Dict[str, dict]] = defaultdict(dict)
    for image in coco["images"]:
        match = PAIR_FILE_PATTERN.match(image["file_name"])
        if not match:
            raise GroundTruthError(f"nombre fuera del formato pNN_<vista>_A|B: {image['file_name']}")
        par, vista, side = match.group(1).lower(), match.group(2), match.group(3).upper()
        if side in sides[(par, vista)]:
            raise GroundTruthError(f"{par} tiene dos imágenes {side}")
        path = os.path.join(images_dir, image["file_name"])
        if not os.path.isfile(path):
            raise GroundTruthError(f"no existe {path}")
        size = (int(image["width"]), int(image["height"])) if "width" in image and "height" in image else None
        sides[(par, vista)][side] = {"path": path, "danos": by_image.get(image["id"], []), "size": size}

    pars = [p for p, _ in sides]
    repeated = sorted({p for p in pars if pars.count(p) > 1})
    if repeated:
        raise GroundTruthError(f"el mismo número de par con vistas distintas: {', '.join(repeated)}")

    pairs = []
    for (par, vista), images in sorted(sides.items()):
        missing = {"A", "B"} - set(images)
        if missing:
            raise GroundTruthError(f"a {par} le falta la imagen {''.join(sorted(missing))}")
        pairs.append(PairGroundTruth(par, vista, images["A"]["path"], images["B"]["path"],
                                     list(images["A"]["danos"]), list(images["B"]["danos"]),
                                     images["A"]["size"], images["B"]["size"]))
    return pairs
