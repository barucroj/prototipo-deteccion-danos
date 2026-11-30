"""The M1 optical preprocessing pipeline (thesis module M1, RF03).

Turns a photo file into the image the detectors receive, plus the metadata
that makes the result traceable. Every step is switched on in
:class:`PreprocessConfig`; with the defaults M1 behaves as before (highlight
removal only, original size). The full pipeline, in order:

1. validate format and resolution (:mod:`src.m1_preprocessing.validation`);
2. load it upright, applying the EXIF orientation;
3. ``vehicle``: detect the vehicle (Mask R-CNN COCO); a photo without one is
   rejected (:mod:`src.m1_preprocessing.vehicle_seg`);
4. ``white_balance`` (gray world on the whole scene) and ``auto_gamma``
   (only when the photo is dark) — point operations, before the resize;
5. ``full_hd``: exactly 1080x1920 (portrait), 1920x1080 (landscape) or
   1080x1080 (square), inferred from the photo, without distortion; enlargements beyond ``max_upscale`` are rejected
   (:mod:`src.m1_preprocessing.full_hd`). Without it, only inside a pair: the
   larger photo of A/B is reduced to the long side of the other
   (:mod:`src.m1_preprocessing.pair_size`);
6. ``vehicle``: vehicle mask with the fine-tuned U2-Net, gated by the box;
7. ``denoise_dark``: non-local means, only on dark and noisy photos;
8. ``specular``: reduce specular highlights (on by default);
9. ``match_pair``: histogram specification of B to A (pairs only);
10. ``clahe``: CLAHE on L, only inside the vehicle when there is a mask;
11. ``flat_background``: neutral gray background (inference only).

Steps 7-11 are neighborhood operations: they run after the fixed size so
their parameters mean the same for every photo. The mask (6) is computed on
the photo as it came and warped with the Full HD affine: on the Full HD
frame its gray bands would make the whole photo look salient to U2-Net. Steps 4 and 7-11 are
photometric; step 5 is geometric and its affine matrix original -> output is
in the metadata, so boxes and masks can be moved between both images.

There is no ImageNet normalization here: torchvision's R-CNNs take RGB in
[0, 1] and normalize and resize inside ``GeneralizedRCNNTransform``.

Two presets: :data:`TRAINING_CONFIG` (no vehicle mask nor background removal,
"full" framing, so close-ups where no car is visible still work and no
annotation is cut) and :data:`INFERENCE_CONFIG` (the same steps plus the
vehicle check, mask, B->A matching and gray background).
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
from src.m1_preprocessing.specular_removal import ShenParams, remove_specular_highlights
from src.m1_preprocessing.validation import (MIN_SHORT_SIDE, ImageInfo, ImageValidationError,
                                             inspect_image, validate_full_hd, validate_image)

#: Neutral gray (ImageNet mean), RGB.
BACKGROUND_RGB = (124, 116, 104)


@dataclass(frozen=True)
class PreprocessConfig:
    """Which optical steps run, and with what parameters.

    Args:
        specular: Reduce specular highlights (Shen & Cai, see
            :mod:`src.m1_preprocessing.specular_removal`).
        clahe: Apply CLAHE on the L channel. Optional in the spec, so off.
        shen: Parameters of the highlight removal.
        clahe_clip_limit / clahe_tile_grid: Parameters of CLAHE.
        white_balance / wb_strength: Gray-world white balance and its strength.
        auto_gamma / gamma_target: Brighten dark photos up to this median luminance.
        dark_luminance: Mean luminance below which a photo counts as dark
            (gamma and denoise only act on dark photos).
        full_hd: Resize to exact Full HD (1080x1920 portrait / 1920x1080 landscape /
            1080x1080 square), the orientation inferred from the photo.
        framing: ``"vehicle"`` (window centered on the car) or ``"full"``
            (whole photo with bands); see :mod:`src.m1_preprocessing.full_hd`.
        vehicle_margin: Margin around the vehicle box in ``"vehicle"`` framing.
        max_upscale: When validating, enlargements of this factor or more are
            rejected (2.0: see :data:`src.m1_preprocessing.full_hd.MAX_UPSCALE`).
        require_full_hd: When validating, accept only photos at least Full HD
            in their orientation (1920x1080 / 1080x1920 / 1080x1080), so they
            are only ever reduced ("Calidad Full HD" in the web interface).
        denoise_dark / noise_sigma_max / denoise_h: Denoise dark photos whose
            estimated noise sigma (at Full HD) exceeds ``noise_sigma_max``.
        vehicle: Detect the vehicle and compute its mask (U2-Net). Needs the
            models in ``models/checkpoints/vehicle_seg``.
        require_vehicle: When validating, reject a photo without a vehicle.
        clahe_on_vehicle: With a mask, apply CLAHE only inside the vehicle.
        match_pair: Histogram specification of B to A (needs a reference).
        flat_background / background_rgb / background_dilate / background_feather:
            Replace the background by a flat color (needs ``vehicle``).
    """

    specular: bool = True
    clahe: bool = False
    shen: ShenParams = field(default_factory=ShenParams)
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


#: Training (M2/M3 retraining): no vehicle check, mask nor background; nothing is cut.
TRAINING_CONFIG = PreprocessConfig(specular=False, clahe=True, white_balance=True, auto_gamma=True,
                                   full_hd=True, framing="full", denoise_dark=True)
#: Inference (web interface): the training steps plus vehicle check, mask, B->A matching and gray background.
INFERENCE_CONFIG = replace(TRAINING_CONFIG, framing="vehicle", vehicle=True, match_pair=True,
                           flat_background=True)
#: Web interface: the inference steps with the whole photo in the frame (gray bands, nothing cut)
#: and "Calidad Full HD" on, i.e. only photos of at least 1920x1080 (or 1080x1920).
APP_CONFIG = replace(INFERENCE_CONFIG, framing="full", require_full_hd=True)


@dataclass
class PreprocessResult:
    """Output of M1 for one photo.

    Args:
        image: (H, W, 3) uint8 BGR image, ready for the detectors.
        metadata: JSON-serializable record of the source file and of every
            transformation applied, in order (see :func:`preprocess_file`).
        mask: uint8 {0, 255} vehicle mask aligned with ``image``, or ``None``.
        reference: ``(image, mask)`` before CLAHE and background: what photo B
            of the pair is matched to when this is photo A.
    """

    image: np.ndarray
    metadata: dict
    mask: Optional[np.ndarray] = None
    reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None


@dataclass
class M1Output:
    """Everything :func:`run_m1` produces for one image."""

    image: np.ndarray
    steps: List[dict]
    mask: Optional[np.ndarray] = None
    full_hd: Optional[dict] = None
    warnings: List[str] = field(default_factory=list)
    reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None


def validate_file(path: str, config: Optional[PreprocessConfig] = None,
                  min_short_side: Optional[int] = None) -> ImageInfo:
    """The entry check of a photo file for ``config``, before it is loaded.

    With ``full_hd`` the size rule is that of Full HD
    (:func:`src.m1_preprocessing.validation.validate_full_hd`): at least Full HD
    with ``require_full_hd``, otherwise an enlargement smaller than
    ``max_upscale``. Without it, a short side of ``min_short_side`` (by default
    :func:`required_short_side`).

    Raises:
        ImageValidationError: when the file fails a check.
    """
    config = config or PreprocessConfig()
    if config.full_hd and min_short_side is None:
        return validate_full_hd(path, config.require_full_hd, config.max_upscale)
    return validate_image(path, required_short_side(config) if min_short_side is None else min_short_side)


def required_short_side(config: Optional[PreprocessConfig] = None) -> int:
    """Minimum short side checked on the file: 800 px, or what ``max_upscale`` allows with ``full_hd`` (540 px)."""
    config = config or PreprocessConfig()
    if config.full_hd:
        return int(math.ceil(fhd.FHD_SHORT / config.max_upscale))
    return MIN_SHORT_SIDE


def load_image(path: str) -> Tuple[np.ndarray, ImageInfo]:
    """Load a JPG/PNG as upright 8-bit BGR, applying its EXIF orientation.

    ``cv2.imread`` also honors EXIF but ``PIL.Image.open`` does not; loading
    every photo through here keeps the two code paths from disagreeing.
    Alpha is dropped.

    Raises:
        ImageValidationError: if the file is missing, unreadable or not JPG/PNG.
    """
    info = inspect_image(path)
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
    return np.ascontiguousarray(np.asarray(upright)[:, :, ::-1]), info


def run_m1(image_bgr: np.ndarray, config: Optional[PreprocessConfig] = None, *,
           reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
           validate: bool = False, segmenter=None, label: str = "La foto") -> M1Output:
    """Run the steps of M1 after loading on an image already in memory.

    Args:
        image_bgr: (H, W, 3) uint8 BGR image, upright.
        reference: ``(image, mask)`` of photo A for ``match_pair``.
        validate: Reject (raise) on a missing vehicle or a too large enlargement.
            Off for dataset images.
        segmenter: A :class:`~src.m1_preprocessing.vehicle_seg.segmenter.VehicleSegmenter`;
            default: the process-wide one.
        label: How the photo is named in error messages.

    Raises:
        ImageValidationError: only with ``validate``.
    """
    config = config or PreprocessConfig()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError(
            f"expected an (H, W, 3) uint8 BGR image, got {image_bgr.shape} {image_bgr.dtype}")

    steps: List[dict] = []
    warnings: List[str] = []
    image = image_bgr

    # 3. Vehicle detection, on the photo as it came.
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

    # 6 (computed here). Vehicle mask on the photo as it came, before Full HD: the gray
    # bands of the Full HD frame would make the whole photo look salient to U2-Net.
    mask = None
    seg = None
    if config.vehicle and dets:
        seg = segmenter.segment(np.ascontiguousarray(image[:, :, ::-1]), dets)
        mask = seg.mask

    # 4. Point operations.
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
    valid = None  # region of the Full HD frame covered by the photo (None = all of it)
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

    # 6. Vehicle mask (recorded after Full HD, where it is used).
    if seg is not None:
        steps.append({"nombre": "mascara_vehiculo",
                      "parametros": {"modelo": "u2net_vehicle", "cobertura": round(seg.coverage, 4),
                                     "fusion_maskrcnn": seg.fused,
                                     "recall_u2net": None if seg.u2net_recall is None else round(seg.u2net_recall, 3)}})

    # 7. Denoise (dark photos only).
    if config.denoise_dark and dark:
        sigma = photometry.noise_sigma(image)
        if sigma > config.noise_sigma_max:
            image = photometry.denoise(image, config.denoise_h)
            steps.append({"nombre": "quitar_ruido", "parametros": {"sigma": round(sigma, 2), "h": config.denoise_h}})

    # 8. Highlights.
    if config.specular:
        image = remove_specular_highlights(image, config.shen)
        steps.append({"nombre": "reflejos_especulares", "parametros": asdict(config.shen)})

    # 9. B -> A.
    if config.match_pair and reference is not None:
        ref_image, ref_mask = reference
        if ref_image.shape == image.shape:
            image = photometry.match_histogram(image, mask, ref_image, ref_mask)
            steps.append({"nombre": "especificacion_histograma",
                          "parametros": {"referencia": "A", "solo_vehiculo": mask is not None and ref_mask is not None}})
        else:
            warnings.append("A y B tienen tamaños distintos: no se igualó el histograma.")
    reference_out = (image.copy(), None if mask is None else mask.copy()) if config.match_pair else None

    # 10. CLAHE.
    if config.clahe:
        on_vehicle = config.clahe_on_vehicle and mask is not None
        if on_vehicle:
            image = photometry.clahe_masked(image, mask, config.clahe_clip_limit, config.clahe_tile_grid)
        elif valid is not None:
            # Only on the photo: tiles mixing photo and band would leave gradients on the flat band.
            image = photometry.clahe_masked(image, valid, config.clahe_clip_limit, config.clahe_tile_grid)
        else:
            image = apply_clahe_rgb(image, clip_limit=config.clahe_clip_limit,
                                    tile_grid_size=tuple(config.clahe_tile_grid))
        parameters = {"clip_limit": config.clahe_clip_limit, "tile_grid_size": list(config.clahe_tile_grid)}
        if config.vehicle:
            parameters["solo_vehiculo"] = on_vehicle
        steps.append({"nombre": "clahe", "parametros": parameters})

    # 11. Background.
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
    """Run the optical steps on an image already in memory (see :func:`run_m1`).

    Highlights go before CLAHE: CLAHE would otherwise stretch contrast around
    the glare that the next step is about to remove.

    Returns:
        ``(image, steps)``: the processed (H, W, 3) uint8 BGR image and one
        ``{"nombre", "parametros"}`` dict per step applied. Same size as the
        input unless ``full_hd`` is on. With every step off the input is
        returned unchanged.
    """
    out = run_m1(image_bgr, config)
    return out.image, out.steps


def preprocess_file(path: str, config: Optional[PreprocessConfig] = None, validate: bool = True,
                    min_short_side: Optional[int] = None,
                    max_long_side: Optional[int] = None, *,
                    reference: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None,
                    label: Optional[str] = None, segmenter=None) -> PreprocessResult:
    """M1 end to end for one photo file.

    Args:
        path: JPG or PNG file.
        config: Optical steps to run; defaults to :class:`PreprocessConfig`.
        validate: Enforce the minimum size (short side of ``min_short_side``
            pixels, by default :func:`required_short_side`), the maximum
            enlargement to Full HD and the presence of a vehicle (when those
            steps are on). The format is always checked. Turn off only for
            dataset images, which are smaller.
        max_long_side: Reduce the upright image to this long side before the
            optical steps (step ``igualar_tamano_par``); ``None`` keeps it.
            The orchestrator sets it to equalize A and B. Ignored with
            ``full_hd``, which already gives both photos the same size.
        reference: ``PreprocessResult.reference`` of photo A, for ``match_pair``.
        label: How the photo is named in error messages (default: file name).

    Returns:
        A :class:`PreprocessResult` whose ``metadata`` is::

            {"archivo": "car.jpg", "formato": "JPG",
             "width_original": 4000, "height_original": 3000,
             "orientacion_exif": 6, "width": 1080, "height": 1920,
             "transformaciones": [{"nombre": "orientacion_exif", "parametros": {...}},
                                  {"nombre": "full_hd", "parametros": {...}}, ...],
             "advertencias": [...]}

        ``width_original`` / ``height_original`` are the stored size;
        ``width`` / ``height`` the size of the returned image. ``advertencias``
        only appears when there is one.

    Raises:
        ImageValidationError: when the file fails a check.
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
