"""Pipeline de preprocesamiento óptico M1 (módulo M1 de la tesis, RF03).

Convierte un archivo de foto en la imagen que reciben los detectores, más los
metadatos que hacen trazable el resultado. Cada paso se activa en
:class:`PreprocessConfig`; por defecto M1 solo valida y carga la foto (tamaño
original). El pipeline completo, en orden:

1. validar formato y resolución (:mod:`src.m1_preprocessing.validation`);
2. cargarla derecha, aplicando la orientación EXIF;
3. ``vehicle``: detectar el vehículo (Mask R-CNN COCO); una foto sin vehículo se
   rechaza (:mod:`src.m1_preprocessing.vehicle_seg`);
4. ``white_balance`` (mundo gris sobre toda la escena) y ``auto_gamma`` (solo si
   la foto es oscura): operaciones puntuales, antes de redimensionar;
5. ``full_hd``: exactamente 1080x1920 (vertical), 1920x1080 (horizontal) o
   1080x1080 (cuadrada), según la foto y sin deformar; se rechazan ampliaciones
   mayores a ``max_upscale`` (:mod:`src.m1_preprocessing.full_hd`). Sin él, solo
   en un par: la foto mayor de A/B se reduce al lado largo de la otra
   (:mod:`src.m1_preprocessing.pair_size`);
6. ``vehicle``: máscara del vehículo con U2-Net afinada, acotada por la caja;
7. ``denoise_dark``: medias no locales, solo en fotos oscuras y ruidosas;
8. ``match_pair``: especificación de histograma de B hacia A (solo en pares);
9. ``clahe``: CLAHE sobre L, solo dentro del vehículo si hay máscara;
10. ``flat_background``: fondo gris neutro (solo inferencia).

Los pasos 7-10 son operaciones de vecindad: corren tras fijar el tamaño para que
sus parámetros signifiquen lo mismo en cada foto. La máscara (6) se calcula sobre
la foto original y se transforma con la afín de Full HD: en el cuadro Full HD las
bandas grises harían que U2-Net viera toda la foto como saliente. Los pasos 4 y
7-10 son fotométricos; el 5 es geométrico y su matriz afín original -> salida va
en los metadatos para mover cajas y máscaras entre ambas imágenes.

Aquí no hay normalización ImageNet: las R-CNN de torchvision reciben RGB en
[0, 1] y normalizan y redimensionan dentro de ``GeneralizedRCNNTransform``.

Dos presets: :data:`TRAINING_CONFIG` (sin máscara ni fondo, encuadre "full", así
funcionan los acercamientos sin auto visible y no se corta ninguna anotación) y
:data:`INFERENCE_CONFIG` (los mismos pasos más verificación de vehículo,
máscara, B->A y fondo gris).
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field, replace
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from src.m1_preprocessing import full_hd as fhd
from src.m1_preprocessing import photometry
from src.m1_preprocessing.normalization import apply_clahe_rgb
from src.m1_preprocessing.pair_size import limit_long_side
from src.m1_preprocessing.validation import (MIN_SHORT_SIDE, ImageInfo, ImageValidationError,
                                             inspect_image, validate_full_hd, validate_image)

#: Gris neutro (media de ImageNet), RGB.
BACKGROUND_RGB = (124, 116, 104)


@dataclass(frozen=True)
class PreprocessConfig:
    """Qué pasos ópticos corren y con qué parámetros.

    Argumentos:
        clahe: Aplica CLAHE sobre el canal L. Opcional en la especificación, así que apagado.
        clahe_clip_limit / clahe_tile_grid: Parámetros de CLAHE.
        white_balance / wb_strength: Balance de blancos de mundo gris y su fuerza.
        auto_gamma / gamma_target: Aclara fotos oscuras hasta esta luminancia mediana.
        dark_luminance: Luminancia media bajo la cual una foto cuenta como oscura
            (gamma y quitar ruido solo actúan en fotos oscuras).
        full_hd: Redimensiona a Full HD exacto (1080x1920 vertical / 1920x1080
            horizontal / 1080x1080 cuadrada), según la orientación de la foto.
        framing: ``"vehicle"`` (ventana centrada en el auto) o ``"full"`` (foto
            completa con bandas); ver :mod:`src.m1_preprocessing.full_hd`.
        vehicle_margin: Margen alrededor de la caja del vehículo en encuadre ``"vehicle"``.
        max_upscale: Al validar, se rechazan ampliaciones de este factor o más
            (2.0: ver :data:`src.m1_preprocessing.full_hd.MAX_UPSCALE`).
        require_full_hd: Al validar, acepta solo fotos de al menos Full HD en su
            orientación (1920x1080 / 1080x1920 / 1080x1080), así solo se reducen
            ("Calidad Full HD" en la interfaz web).
        denoise_dark / noise_sigma_max / denoise_h: Quita ruido a fotos oscuras
            cuya sigma de ruido estimada (en Full HD) supera ``noise_sigma_max``.
        vehicle: Detecta el vehículo y calcula su máscara (U2-Net). Requiere los
            modelos de ``models/checkpoints/vehicle_seg``.
        require_vehicle: Al validar, rechaza una foto sin vehículo.
        clahe_on_vehicle: Con máscara, aplica CLAHE solo dentro del vehículo.
        match_pair: Especificación de histograma de B hacia A (requiere referencia).
        flat_background / background_rgb / background_dilate / background_feather:
            Reemplaza el fondo por un color plano (requiere ``vehicle``).
    """

    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    white_balance: bool = False
    wb_strength: float = 0.7
    auto_gamma: bool = False
    gamma_target: float = 0.45
    dark_luminance: float = 0.30
    full_hd: bool = False
    framing: str = "vehicle"
    vehicle_margin: float = 0.08
    max_upscale: float = fhd.MAX_UPSCALE
    require_full_hd: bool = False
    denoise_dark: bool = False
    noise_sigma_max: float = 3.0
    denoise_h: float = 5.0
    vehicle: bool = False
    require_vehicle: bool = True
    clahe_on_vehicle: bool = True
    match_pair: bool = False
    flat_background: bool = False
    background_rgb: Tuple[int, int, int] = BACKGROUND_RGB
    background_dilate: int = 2
    background_feather: float = 1.5

    def __post_init__(self):
        if self.framing not in ("vehicle", "full"):
            raise ValueError(f"framing debe ser 'vehicle' o 'full', no {self.framing!r}")
        if self.flat_background and not self.vehicle:
            raise ValueError("flat_background necesita vehicle=True (la máscara del vehículo)")


#: Entrenamiento (reentrenar M2/M3): sin verificación de vehículo, máscara ni fondo; no se corta nada.
TRAINING_CONFIG = PreprocessConfig(clahe=True, white_balance=True, auto_gamma=True,
                                   full_hd=True, framing="full", denoise_dark=True)
#: Inferencia (interfaz web): los pasos de entrenamiento más verificación de vehículo, máscara, B->A y fondo gris.
INFERENCE_CONFIG = replace(TRAINING_CONFIG, framing="vehicle", vehicle=True, match_pair=True,
                           flat_background=True)
#: Interfaz web: los pasos de inferencia con la foto completa en el cuadro (bandas grises, sin cortes)
#: y "Calidad Full HD" activa, es decir, solo fotos de al menos 1920x1080 (o 1080x1920).
APP_CONFIG = replace(INFERENCE_CONFIG, framing="full", require_full_hd=True)


@dataclass
class PreprocessResult:
    """Salida de M1 para una foto.

    Argumentos:
        image: Imagen BGR uint8 (H, W, 3), lista para los detectores.
        metadata: Registro serializable a JSON del archivo de origen y de cada
            transformación aplicada, en orden (ver :func:`preprocess_file`).
        mask: Máscara del vehículo uint8 {0, 255} alineada con ``image``, o ``None``.
        reference: ``(image, mask)`` antes de CLAHE y fondo: a lo que se iguala la
            foto B del par cuando esta es la foto A.
    """

    image: np.ndarray
    metadata: dict
    mask: Optional[np.ndarray] = None
    reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None


@dataclass
class M1Output:
    """Todo lo que produce :func:`run_m1` para una imagen."""

    image: np.ndarray
    steps: List[dict]
    mask: Optional[np.ndarray] = None
    full_hd: Optional[dict] = None
    warnings: List[str] = field(default_factory=list)
    reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None


def validate_file(path: str, config: Optional[PreprocessConfig] = None,
                  min_short_side: Optional[int] = None) -> ImageInfo:
    """Verificación de entrada de un archivo de foto para ``config``, antes de cargarlo.

    Con ``full_hd`` la regla de tamaño es la de Full HD
    (:func:`src.m1_preprocessing.validation.validate_full_hd`): al menos Full HD
    con ``require_full_hd``; si no, una ampliación menor que ``max_upscale``. Sin
    él, un lado corto de ``min_short_side`` (por defecto :func:`required_short_side`).

    Lanza:
        ImageValidationError: si el archivo no pasa una verificación.
    """
    config = config or PreprocessConfig()
    if config.full_hd and min_short_side is None:
        return validate_full_hd(path, config.require_full_hd, config.max_upscale)
    return validate_image(path, required_short_side(config) if min_short_side is None else min_short_side)


def required_short_side(config: Optional[PreprocessConfig] = None) -> int:
    """Lado corto mínimo verificado en el archivo: 800 px, o lo que permite ``max_upscale`` con ``full_hd`` (540 px)."""
    config = config or PreprocessConfig()
    if config.full_hd:
        return int(math.ceil(fhd.FHD_SHORT / config.max_upscale))
    return MIN_SHORT_SIDE


def load_image(path: str) -> Tuple[np.ndarray, ImageInfo]:
    """Carga un JPG/PNG como BGR de 8 bits derecho, aplicando su orientación EXIF.

    ``cv2.imread`` también respeta EXIF pero ``PIL.Image.open`` no; cargar todas
    las fotos por aquí evita que ambos caminos discrepen. Se descarta el alfa.

    Lanza:
        ImageValidationError: si el archivo falta, es ilegible o no es JPG/PNG.
    """
    info = inspect_image(path)
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
    return np.ascontiguousarray(np.asarray(upright)[:, :, ::-1]), info


def run_m1(image_bgr: np.ndarray, config: Optional[PreprocessConfig] = None, *,
           reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
           validate: bool = False, segmenter=None, label: str = "La foto") -> M1Output:
    """Corre los pasos de M1 posteriores a la carga sobre una imagen ya en memoria.

    Argumentos:
        image_bgr: Imagen BGR uint8 (H, W, 3), derecha.
        reference: ``(image, mask)`` de la foto A para ``match_pair``.
        validate: Rechaza (lanza error) si falta el vehículo o la ampliación es
            excesiva. Apagado para imágenes de dataset.
        segmenter: Un :class:`~src.m1_preprocessing.vehicle_seg.segmenter.VehicleSegmenter`;
            por defecto, el del proceso.
        label: Cómo se nombra la foto en los mensajes de error.

    Lanza:
        ImageValidationError: solo con ``validate``.
    """
    config = config or PreprocessConfig()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError(
            f"expected an (H, W, 3) uint8 BGR image, got {image_bgr.shape} {image_bgr.dtype}")

    steps: List[dict] = []
    warnings: List[str] = []
    image = image_bgr

    # 3. Detección del vehículo, sobre la foto tal como llegó.
    dets: list = []
    if config.vehicle:
        if segmenter is None:
            from src.m1_preprocessing.vehicle_seg.segmenter import get_segmenter
            segmenter = get_segmenter()
        dets = segmenter.detect(np.ascontiguousarray(image[:, :, ::-1]))
        if not dets and validate and config.require_vehicle:
            raise ImageValidationError(
                "sin_vehiculo", f"{label}: no se detectó ningún vehículo. Toma la foto con el auto a la vista.")
        steps.append({"nombre": "deteccion_vehiculo",
                      "parametros": {"vehiculos": len(dets),
                                     "principal": None if not dets else {
                                         "clase": dets[0]["label"], "score": round(dets[0]["score"], 3),
                                         "caja_xyxy": [round(v, 1) for v in dets[0]["box"]]}}})
        if not dets:
            warnings.append("No se detectó ningún vehículo: sin máscara ni fondo plano.")

    # 6 (se calcula aquí). Máscara del vehículo sobre la foto tal como llegó, antes de Full HD: las
    # bandas grises del cuadro Full HD harían que U2-Net viera toda la foto como saliente.
    mask = None
    seg = None
    if config.vehicle and dets:
        seg = segmenter.segment(np.ascontiguousarray(image[:, :, ::-1]), dets)
        mask = seg.mask

    # 4. Operaciones puntuales.
    lum = photometry.luminance(image)
    dark = lum < config.dark_luminance
    if config.white_balance:
        image, gains = photometry.white_balance(image, config.wb_strength)
        steps.append({"nombre": "balance_blancos",
                      "parametros": {"fuerza": config.wb_strength, "ganancias_bgr": gains}})
    if config.auto_gamma and dark:
        image, gamma = photometry.auto_gamma(image, config.gamma_target)
        if gamma != 1.0:
            steps.append({"nombre": "gamma", "parametros": {"gamma": gamma, "luminancia": round(lum, 3),
                                                            "objetivo": config.gamma_target}})

    # 5. Full HD.
    params = None
    valid = None  # región del cuadro Full HD que cubre la foto (None = todo)
    if config.full_hd:
        box = dets[0]["box"] if dets else None
        params = fhd.plan(image.shape, box, config.framing, config.vehicle_margin)
        if validate and params["escala"] >= config.max_upscale:
            h, w = image.shape[:2]
            raise ImageValidationError(
                "resolucion",
                f"{label}: {w}×{h} es demasiado pequeña; llevarla a Full HD la ampliaría "
                f"×{params['escala']:.2f} (se aceptan ampliaciones menores a ×{config.max_upscale:g}) "
                f"y los detalles serían inventados.")
        if params["ampliada"]:
            warnings.append(f"Imagen menor a Full HD: se amplió ×{params['escala']:.2f}.")
        image = fhd.apply_plan(image, params, fill_rgb=config.background_rgb)
        if params["bandas"]:
            valid = fhd.apply_plan(np.full(image_bgr.shape[:2], 255, np.uint8), params, is_mask=True)
        if mask is not None:
            mask = fhd.apply_plan(mask, params, is_mask=True)
        steps.append({"nombre": fhd.STEP_NAME, "parametros": params})

    # 6. Máscara del vehículo (se registra tras Full HD, donde se usa).
    if seg is not None:
        steps.append({"nombre": "mascara_vehiculo",
                      "parametros": {"modelo": "u2net_vehicle", "cobertura": round(seg.coverage, 4),
                                     "fusion_maskrcnn": seg.fused,
                                     "recall_u2net": None if seg.u2net_recall is None else round(seg.u2net_recall, 3)}})

    # 7. Quitar ruido (solo fotos oscuras).
    if config.denoise_dark and dark:
        sigma = photometry.noise_sigma(image)
        if sigma > config.noise_sigma_max:
            image = photometry.denoise(image, config.denoise_h)
            steps.append({"nombre": "quitar_ruido", "parametros": {"sigma": round(sigma, 2), "h": config.denoise_h}})

    # 8. B -> A.
    if config.match_pair and reference is not None:
        ref_image, ref_mask = reference
        if ref_image.shape == image.shape:
            image = photometry.match_histogram(image, mask, ref_image, ref_mask)
            steps.append({"nombre": "especificacion_histograma",
                          "parametros": {"referencia": "A", "solo_vehiculo": mask is not None and ref_mask is not None}})
        else:
            warnings.append("A y B tienen tamaños distintos: no se igualó el histograma.")
    reference_out = (image.copy(), None if mask is None else mask.copy()) if config.match_pair else None

    # 9. CLAHE.
    if config.clahe:
        on_vehicle = config.clahe_on_vehicle and mask is not None
        if on_vehicle:
            image = photometry.clahe_masked(image, mask, config.clahe_clip_limit, config.clahe_tile_grid)
        elif valid is not None:
            # Solo sobre la foto: mosaicos que mezclen foto y banda dejarían gradientes en la banda plana.
            image = photometry.clahe_masked(image, valid, config.clahe_clip_limit, config.clahe_tile_grid)
        else:
            image = apply_clahe_rgb(image, clip_limit=config.clahe_clip_limit,
                                    tile_grid_size=tuple(config.clahe_tile_grid))
        parameters = {"clip_limit": config.clahe_clip_limit, "tile_grid_size": list(config.clahe_tile_grid)}
        if config.vehicle:
            parameters["solo_vehiculo"] = on_vehicle
        steps.append({"nombre": "clahe", "parametros": parameters})

    # 10. Fondo.
    if config.flat_background and mask is not None:
        image = photometry.flat_background(image, mask, config.background_rgb, config.background_dilate,
                                           config.background_feather)
        steps.append({"nombre": "fondo_plano",
                      "parametros": {"color_rgb": list(config.background_rgb), "dilatar": config.background_dilate,
                                     "suavizar": config.background_feather}})

    return M1Output(image=image, steps=steps, mask=mask, full_hd=params, warnings=warnings,
                    reference=reference_out)


def preprocess_image(image_bgr: np.ndarray,
                     config: Optional[PreprocessConfig] = None) -> Tuple[np.ndarray, List[dict]]:
    """Corre los pasos ópticos sobre una imagen ya en memoria (ver :func:`run_m1`).

    Devuelve:
        ``(image, steps)``: la imagen BGR uint8 (H, W, 3) procesada y un dict
        ``{"nombre", "parametros"}`` por paso aplicado. Mismo tamaño que la
        entrada salvo con ``full_hd``. Con todo apagado devuelve la entrada igual.
    """
    out = run_m1(image_bgr, config)
    return out.image, out.steps


def preprocess_file(path: str, config: Optional[PreprocessConfig] = None, validate: bool = True,
                    min_short_side: Optional[int] = None,
                    max_long_side: Optional[int] = None, *,
                    reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
                    label: Optional[str] = None, segmenter=None) -> PreprocessResult:
    """M1 completo para un archivo de foto.

    Argumentos:
        path: Archivo JPG o PNG.
        config: Pasos ópticos a correr; por defecto :class:`PreprocessConfig`.
        validate: Exige el tamaño mínimo (lado corto de ``min_short_side`` px,
            por defecto :func:`required_short_side`), la ampliación máxima a
            Full HD y que haya vehículo (si esos pasos están activos). El formato
            siempre se verifica. Apagar solo para imágenes de dataset, que son
            más pequeñas.
        max_long_side: Reduce la imagen derecha a este lado largo antes de los
            pasos ópticos (paso ``igualar_tamano_par``); ``None`` la conserva. El
            orquestador lo usa para igualar A y B. Se ignora con ``full_hd``, que
            ya da a ambas fotos el mismo tamaño.
        reference: ``PreprocessResult.reference`` de la foto A, para ``match_pair``.
        label: Cómo se nombra la foto en los mensajes de error (por defecto, el
            nombre del archivo).

    Devuelve:
        Un :class:`PreprocessResult` cuyo ``metadata`` es::

            {"archivo": "car.jpg", "formato": "JPG",
             "width_original": 4000, "height_original": 3000,
             "orientacion_exif": 6, "width": 1080, "height": 1920,
             "transformaciones": [{"nombre": "orientacion_exif", "parametros": {...}},
                                  {"nombre": "full_hd", "parametros": {...}}, ...],
             "advertencias": [...]}

        ``width_original`` / ``height_original`` son el tamaño guardado;
        ``width`` / ``height`` el de la imagen devuelta. ``advertencias`` solo
        aparece si hay alguna.

    Lanza:
        ImageValidationError: si el archivo no pasa una verificación.
    """
    config = config or PreprocessConfig()
    name = os.path.basename(path)
    if validate:
        validate_file(path, config, min_short_side)
    image, info = load_image(path)

    steps: List[dict] = []
    if info.exif_orientation != 1:
        steps.append({"nombre": "orientacion_exif",
                      "parametros": {"orientacion": info.exif_orientation}})
    if not config.full_hd:
        image, resize_step = limit_long_side(image, max_long_side)
        if resize_step:
            steps.append(resize_step)
    out = run_m1(image, config, reference=reference, validate=validate,
                 segmenter=segmenter, label=label or name)
    steps.extend(out.steps)

    height, width = out.image.shape[:2]
    metadata = {
        "archivo": name,
        "formato": info.format,
        "width_original": info.width,
        "height_original": info.height,
        "orientacion_exif": info.exif_orientation,
        "width": int(width),
        "height": int(height),
        "transformaciones": steps,
    }
    if out.warnings:
        metadata["advertencias"] = out.warnings
    return PreprocessResult(image=out.image, metadata=metadata, mask=out.mask, reference=out.reference)
