"""Dataset sintetico para fine-tuning: vehiculos recortados (batch1/2) pegados sobre fondos reales.

Puntos clave para que el modelo NO aprenda atajos del pegado:
  * borde del alfa suavizado (feather) -> no hay un corte perfecto que delate la mascara
  * jitter de color independiente en auto y fondo + armonizacion parcial hacia el fondo
  * sombra de contacto bajo el auto, blur, ruido y recompresion JPEG del compuesto final
  * escala/posicion aleatoria: el auto puede salirse del cuadro (como en tomas cercanas)
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .model import _MEAN, _STD


def vehicle_id(key: str) -> str:
    """batch1__p03_duster-right-door1_A -> batch1/duster. Agrupa todas las tomas del mismo auto."""
    batch, name = key.split("__", 1)
    model = name.split("_", 1)[1].split("-")[0] if "_" in name else name
    return f"{batch}/{model}"


def load_split(src_dir: Path, val_frac: float = 0.2, seed: int = 0) -> tuple[list[str], list[str]]:
    """Divide por VEHICULO (todas sus tomas A/B y angulos juntos) y omite duplicados exactos.

    Asi la validacion mide si el modelo generaliza a autos que nunca vio.
    """
    rows = list(csv.DictReader(open(src_dir / "manifest.csv", encoding="utf-8")))
    rows = [r for r in rows if not r["duplicate_of"]]
    groups: dict[str, list[str]] = {}
    for r in rows:
        groups.setdefault(vehicle_id(r["key"]), []).append(r["file"])
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    val, train = [], []
    for g in names:
        (val if len(val) < val_frac * len(rows) else train).extend(groups[g])
    return train, val


def crop_to_cuts(img: np.ndarray, mask: np.ndarray, tol: float = 0.006, min_run: float = 0.3):
    """Recorta la imagen justo en los bordes donde el auto esta 'cortado' por la foto original.

    La herramienta de remocion de fondo a veces deja relleno alrededor (lienzo cuadrado), asi que el
    corte no coincide con el borde de la imagen. Un corte se reconoce como un borde RECTO y largo en
    el extremo de la silueta (>min_run de la altura/anchura del auto pegado al extremo).
    """
    m = mask > 127
    if not m.any():
        return img, mask
    h, w = m.shape
    ys, xs = np.where(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
    right = np.array([np.nonzero(m[r])[0][-1] for r in rows])
    left = np.array([np.nonzero(m[r])[0][0] for r in rows])
    bottom = np.array([np.nonzero(m[:, c])[0][-1] for c in cols])
    top = np.array([np.nonzero(m[:, c])[0][0] for c in cols])
    cut = {
        "l": (left <= x0 + tol * w).mean() > min_run, "r": (right >= x1 - tol * w).mean() > min_run,
        "t": (top <= y0 + tol * h).mean() > min_run, "b": (bottom >= y1 - tol * h).mean() > min_run,
    }
    xa = x0 if cut["l"] else 0
    xb = x1 + 1 if cut["r"] else w
    ya = y0 if cut["t"] else 0
    yb = y1 + 1 if cut["b"] else h
    return img[ya:yb, xa:xb], mask[ya:yb, xa:xb]


def _touches(mask: np.ndarray, frac: float = 0.05, band: float = 0.01) -> dict[str, bool]:
    """Que bordes de la imagen corta el vehiculo (>frac del borde es auto)."""
    m = mask > 127
    kx, ky = max(2, int(m.shape[1] * band)), max(2, int(m.shape[0] * band))  # franja: la herramienta deja margen
    return {"l": m[:, :kx].any(1).mean() > frac, "r": m[:, -kx:].any(1).mean() > frac,
            "t": m[:ky].any(0).mean() > frac, "b": m[-ky:].any(0).mean() > frac}


def _offset(rng: random.Random, size: int, s: float, lo_cut: bool, hi_cut: bool, slack: float) -> float:
    """Traslacion t para x' = s*x + t respetando bordes cortados (lo: x'=0 en x=0, hi: x'=size en x=size)."""
    lo, hi = size * (1 - s) - slack * size, slack * size      # rango libre
    if lo_cut:
        hi = min(hi, 0.0)                                       # borde izquierdo/superior fuera del lienzo
    if hi_cut:
        lo = max(lo, size * (1 - s))                            # borde derecho/inferior fuera del lienzo
    if lo > hi:
        lo = hi = (min(0.0, size * (1 - s)) if lo_cut else size * (1 - s))
    return rng.uniform(lo, hi)


def _cover_resize(img: np.ndarray, w: int, h: int, rng: random.Random) -> np.ndarray:
    s = max(w / img.shape[1], h / img.shape[0]) * rng.uniform(1.0, 1.4)
    img = cv2.resize(img, (max(w, int(img.shape[1] * s + 1)), max(h, int(img.shape[0] * s + 1))))
    x, y = rng.randint(0, img.shape[1] - w), rng.randint(0, img.shape[0] - h)
    return img[y:y + h, x:x + w]


def _color_jitter(img: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    img = img.astype(np.float32)
    img = img * rng.uniform(1 - 0.35 * strength, 1 + 0.35 * strength)            # brillo
    m = img.mean()
    img = (img - m) * rng.uniform(1 - 0.3 * strength, 1 + 0.3 * strength) + m   # contraste
    img = img * np.array([rng.uniform(1 - 0.08 * strength, 1 + 0.08 * strength) for _ in range(3)])  # tinte
    return np.clip(img, 0, 255)


class CompositeVehicleDataset(Dataset):
    def __init__(self, src_dir: Path, files: list[str], bg_files: list[Path], size: int = 320,
                 length: int = 2000, train: bool = True, seed: int = 0, work_side: int = 400):
        self.size, self.length, self.train, self.seed = size, length, train, seed
        self.bg_files = bg_files
        self.cars = []
        for f in files:
            img = cv2.imread(str(src_dir / "images" / f))
            mask = cv2.imread(str(src_dir / "masks" / (Path(f).stem + ".png")), cv2.IMREAD_GRAYSCALE)
            img, mask = crop_to_cuts(img, mask)
            s = work_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            self.cars.append((img, mask))

    def __len__(self):
        return self.length

    def compose(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        # Validacion determinista (misma muestra cada epoca); entrenamiento aleatorio.
        rng = random.Random(idx * 7919 + self.seed) if not self.train else random.Random()
        car, mask = self.cars[idx % len(self.cars)] if not self.train else rng.choice(self.cars)
        h, w = car.shape[:2]
        bg = cv2.imread(str(rng.choice(self.bg_files)))
        bg = _cover_resize(bg, w, h, rng)

        if rng.random() < 0.5:  # espejo horizontal
            car, mask = car[:, ::-1], mask[:, ::-1]

        # Escala y desplazamiento. Si el auto esta cortado por un borde de la foto original,
        # ese borde debe seguir fuera del lienzo: si no, aparecerian cortes rectos irreales.
        t = _touches(mask)
        s = rng.uniform(1.0, 1.3) if ((t["l"] and t["r"]) or (t["t"] and t["b"])) else rng.uniform(0.5, 1.05)
        tx = _offset(rng, w, s, t["l"], t["r"], slack=0.3)
        ty = _offset(rng, h, s, t["t"], t["b"], slack=0.15)
        M = np.float32([[s, 0, tx], [0, s, ty]])
        car_w = cv2.warpAffine(car, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        mask_w = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

        # Jitter de color independiente + armonizacion parcial del auto hacia el fondo
        strength = 1.0 if self.train else 0.5
        car_f = _color_jitter(car_w, rng, strength)
        bg_f = _color_jitter(bg, rng, strength)
        m_bool = mask_w > 127
        if m_bool.any():
            car_mean = car_f[m_bool].mean(0)
            car_f = car_f + (bg_f.reshape(-1, 3).mean(0) - car_mean) * rng.uniform(0, 0.25)

        # Sombra de contacto bajo el vehiculo
        if rng.random() < 0.6 and m_bool.any():
            ys, xs = np.where(m_bool)
            shadow = np.zeros((h, w), np.float32)
            cx, cy = int(xs.mean()), int(ys.max())
            ax, ay = max(2, int((xs.max() - xs.min()) * 0.55)), max(2, int(h * rng.uniform(0.02, 0.06)))
            cv2.ellipse(shadow, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
            shadow = cv2.GaussianBlur(shadow, (0, 0), max(1, ay))
            bg_f = bg_f * (1 - rng.uniform(0.3, 0.6) * shadow[..., None])

        # Alfa con borde suave (evita el atajo de "borde perfecto")
        alpha = mask_w.astype(np.float32) / 255
        alpha = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(0.6, 1.8))[..., None]
        comp = car_f * alpha + bg_f * (1 - alpha)

        # Degradaciones globales de camara
        if rng.random() < 0.3:
            comp = cv2.GaussianBlur(comp, (0, 0), rng.uniform(0.5, 1.5))
        if rng.random() < 0.4:
            comp = comp + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 8), comp.shape)
        comp = np.clip(comp, 0, 255).astype(np.uint8)
        if rng.random() < 0.5:
            q = rng.randint(40, 90)
            comp = cv2.imdecode(cv2.imencode(".jpg", comp, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
        gt = (mask_w > 127).astype(np.uint8) * 255
        return comp, gt

    def __getitem__(self, idx):
        comp, gt = self.compose(idx)
        rgb = cv2.resize(comp, (self.size, self.size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        gt = cv2.resize(gt, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        x = rgb.astype(np.float32) / max(float(rgb.max()), 1e-6)
        x = (x - _MEAN) / _STD
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()).float(),
                torch.from_numpy(gt[None].astype(np.float32) / 255))
