"""Run a rental pair A/B through M1 -> M2 -> M3 -> M4 with each model loaded once.

:class:`PairPipeline` holds the parts and damage Mask R-CNNs; the web
interface creates one and reuses it for every pair.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.m1_preprocessing.pipeline import (PreprocessConfig, PreprocessResult, preprocess_file,
                                           required_short_side)
from src.m1_preprocessing.pair_size import pair_max_long_sides, upright_size
from src.m1_preprocessing.session import SHOTS, expected_orientation, validate_session
from src.m1_preprocessing.validation import ImageValidationError, inspect_image, validate_image
from src.m3_damage.assignment.analyze import (DEFAULT_DAMAGE_THRESHOLD, DEFAULT_MIN_OVERLAP,
                                              DEFAULT_PART_THRESHOLD, ImageAnalysis, analyze_image,
                                              split_support)
from src.m3_damage.assignment.merge import MergeSettings
from src.m4_comparison.damages import DEFAULT_DAMAGE_MAX_DISTANCE, DEFAULT_HYSTERESIS_THRESHOLD
from src.m4_comparison.parts import DEFAULT_PART_MAX_DISTANCE
from src.m4_comparison.render import draw_change_map
from src.m4_comparison.report import build_report
from src.m4_comparison.view_check import (DEFAULT_MIN_VIEW_OVERLAP, DEFAULT_MIN_VIEW_POINTS, car_region,
                                          check_same_view)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PARTS_CHECKPOINT = os.path.join(PROJECT_ROOT, "models", "checkpoints", "car_parts", "v3_mix", "best_model.pth")
DEFAULT_DAMAGE_CHECKPOINT = os.path.join(PROJECT_ROOT, "models", "checkpoints", "damage", "v2", "best_model.pth")


@dataclass(frozen=True)
class PipelineSettings:
    """What the user can change between two runs without reloading the models.

    Args:
        preprocess: Optical steps of M1. The current checkpoints were trained
            on raw images, so highlight removal is off by default here. Models
            retrained with ``--preprocess m1_v2`` take
            :data:`src.m1_preprocessing.pipeline.INFERENCE_CONFIG`.
        validate: Enforce the minimum image size (short side of 800 px; with
            Full HD, at most a x2 enlargement), the expected orientation and,
            with the vehicle step, that there is a vehicle.
        equalize_size: Reduce the larger photo of the pair to the long side of
            the other (M1, :mod:`src.m1_preprocessing.pair_size`); on by default.
            Not needed with Full HD, which gives both photos the same size.
        merge: Merging of same-type damages in the same region (M3); on by default.
        hysteresis_threshold: Low threshold of the hysteresis of M4: a damage
            of one photo is searched among the detections of the other down
            to this confidence before calling it new or not visible
            (:mod:`src.m4_comparison.damages`). ``None`` turns it off; at or
            above ``damage_threshold`` it has no effect.
    """

    preprocess: PreprocessConfig = field(default_factory=lambda: PreprocessConfig(specular=False))
    validate: bool = True
    equalize_size: bool = True
    part_threshold: float = DEFAULT_PART_THRESHOLD
    damage_threshold: float = DEFAULT_DAMAGE_THRESHOLD
    min_overlap: float = DEFAULT_MIN_OVERLAP
    merge: MergeSettings = field(default_factory=MergeSettings)
    part_max_distance: float = DEFAULT_PART_MAX_DISTANCE
    damage_max_distance: float = DEFAULT_DAMAGE_MAX_DISTANCE
    hysteresis_threshold: Optional[float] = DEFAULT_HYSTERESIS_THRESHOLD
    min_view_points: int = DEFAULT_MIN_VIEW_POINTS
    min_view_overlap: float = DEFAULT_MIN_VIEW_OVERLAP


@dataclass
class ImageResult:
    """One photo of the pair after M1 and M3.

    Args:
        image: The BGR image the detectors saw (after M1).
        metadata: M1 metadata (source file, size, transformations).
        analysis: M3 result (report + masks).
        seconds: Wall time of M1 and of M2+M3, ``{"m1": .., "m2_m3": ..}``.
        support: Detections between the hysteresis threshold and the damage
            threshold, only used by M4 as partners; ``None`` without hysteresis.
        vehicle_mask: Vehicle mask of M1 (uint8 {0, 255}), when M1 computed one.
    """

    image: np.ndarray
    metadata: dict
    analysis: ImageAnalysis
    seconds: Dict[str, float]
    support: Optional[ImageAnalysis] = None
    vehicle_mask: Optional[np.ndarray] = None


@dataclass
class PairResult:
    """Both images plus the M4 report and its change map (BGR, drawn on B).

    ``change_map`` is ``None`` when the pair failed the view check.
    """

    a: ImageResult
    b: ImageResult
    comparison: dict
    change_map: Optional[np.ndarray]

    def to_json(self) -> dict:
        """JSON-serializable record of the whole pair (no masks or pixels)."""
        return {
            "A": {"m1": self.a.metadata, "m3": self.a.analysis.report, "segundos": self.a.seconds},
            "B": {"m1": self.b.metadata, "m3": self.b.analysis.report, "segundos": self.b.seconds},
            "m4": self.comparison,
        }


class PairPipeline:
    """The orchestrator. Pass loaded models in, or build them with :meth:`from_checkpoints`."""

    def __init__(self, parts_model, part_categories: Dict[int, str],
                 damage_model, damage_categories: Dict[int, str], device,
                 checkpoints: Optional[Dict[str, str]] = None):
        self.parts_model = parts_model
        self.part_categories = part_categories
        self.damage_model = damage_model
        self.damage_categories = damage_categories
        self.device = device
        self.checkpoints = checkpoints

    @classmethod
    def from_checkpoints(cls, parts_checkpoint: str = DEFAULT_PARTS_CHECKPOINT,
                         damage_checkpoint: str = DEFAULT_DAMAGE_CHECKPOINT, device=None) -> "PairPipeline":
        import torch

        from src.detection_common.predict import load_checkpoint

        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        parts_model, part_categories = load_checkpoint(parts_checkpoint, device)
        damage_model, damage_categories = load_checkpoint(damage_checkpoint, device)
        return cls(parts_model, part_categories, damage_model, damage_categories, device,
                   checkpoints={"partes": parts_checkpoint, "danos": damage_checkpoint})

    def preprocess(self, path: str, label: str, settings: PipelineSettings, file_name: Optional[str] = None,
                   max_long_side: Optional[int] = None, orientation: Optional[str] = None,
                   reference=None) -> Tuple[PreprocessResult, float]:
        """M1 on one photo file; returns the result and its wall time in seconds.

        Raises:
            ImageValidationError: when M1 rejects the file.
        """
        start = time.perf_counter()
        pre = preprocess_file(path, settings.preprocess, validate=settings.validate,
                              max_long_side=max_long_side, orientation=orientation, reference=reference,
                              label=f"Foto {label}" + (f" ({file_name})" if file_name else ""))
        if file_name:
            pre.metadata["archivo"] = file_name
        return pre, time.perf_counter() - start

    def detect(self, pre: PreprocessResult, label: str, settings: PipelineSettings,
               m1_seconds: float = 0.0) -> ImageResult:
        """M2+M3 on an image already through M1."""
        low = settings.hysteresis_threshold
        hysteresis = low is not None and low < settings.damage_threshold
        start = time.perf_counter()
        analysis = analyze_image(pre.image, self.parts_model, self.part_categories,
                                 self.damage_model, self.damage_categories, self.device,
                                 image_label=label, file_name=pre.metadata["archivo"],
                                 part_threshold=settings.part_threshold,
                                 damage_threshold=low if hysteresis else settings.damage_threshold,
                                 min_overlap=settings.min_overlap, merge=settings.merge)
        support = None
        if hysteresis:
            analysis, support = split_support(analysis, settings.damage_threshold)
        m3_seconds = time.perf_counter() - start
        return ImageResult(image=pre.image, metadata=pre.metadata, analysis=analysis,
                           seconds={"m1": round(m1_seconds, 2), "m2_m3": round(m3_seconds, 2)}, support=support,
                           vehicle_mask=pre.mask)

    def analyze_image(self, path: str, label: str, settings: PipelineSettings,
                      file_name: Optional[str] = None, max_long_side: Optional[int] = None,
                      orientation: Optional[str] = None) -> ImageResult:
        """M1 then M2+M3 on one photo file.

        Args:
            max_long_side: Long-side limit set by :meth:`analyze_pair` to
                equalize A and B; ``None`` keeps the size.
            orientation: Expected orientation of the session shot, if any.

        Raises:
            ImageValidationError: when M1 rejects the file.
        """
        pre, m1_seconds = self.preprocess(path, label, settings, file_name, max_long_side, orientation)
        return self.detect(pre, label, settings, m1_seconds)

    def compare(self, result_a: ImageResult, result_b: ImageResult, settings: PipelineSettings,
                force: bool = False) -> Tuple[dict, Optional[np.ndarray]]:
        """M4 on two analyzed images: view check, report and change map.

        Args:
            force: Compare even if the view check fails. Recorded in the report.

        Returns:
            The M4 report and the change map, ``None`` for a blocked pair.
        """
        analysis_a, analysis_b = result_a.analysis, result_b.analysis
        view = check_same_view(result_a.image, result_b.image,
                               car_region(analysis_a.parts.masks, *result_a.image.shape[:2]),
                               car_region(analysis_b.parts.masks, *result_b.image.shape[:2]),
                               settings.min_view_points, settings.min_view_overlap)

        report_b = analysis_b.report
        hysteresis = result_a.support is not None and result_b.support is not None
        comparison = build_report(analysis_a.report, report_b, settings.part_max_distance,
                                  settings.damage_max_distance, modelos=self.checkpoints,
                                  vista=view.to_json(), forzada=force and not view.comparable,
                                  apoyo_a=result_a.support.report["danos"] if hysteresis else None,
                                  apoyo_b=result_b.support.report["danos"] if hysteresis else None,
                                  umbral_apoyo=settings.hysteresis_threshold if hysteresis else None)
        if comparison["mapa_cambios"] is None:
            return comparison, None
        masks_b = {dano["id"]: mask for dano, mask in zip(report_b["danos"], analysis_b.damages.masks)}
        if hysteresis:
            masks_b.update({dano["id"]: mask for dano, mask in
                            zip(result_b.support.report["danos"], result_b.support.damages.masks)})
        return comparison, draw_change_map(result_b.image, comparison, masks_b)

    def analyze_pair(self, path_a: str, path_b: str, settings: Optional[PipelineSettings] = None,
                     name_a: Optional[str] = None, name_b: Optional[str] = None,
                     force: bool = False, orientation: Optional[str] = None) -> PairResult:
        """Both photos of a rental through every module.

        Both files go through M1 before any detector runs, so a rejected
        photo B does not cost an inference on A. With ``equalize_size`` (and
        no Full HD) the larger photo is reduced to the long side of the
        other. With ``match_pair`` B is matched to A's histogram.

        Args:
            orientation: Expected orientation of the session shot
                (``"vertical"``/``"horizontal"``); ``None`` accepts either.
        """
        settings = settings or PipelineSettings()
        config = settings.preprocess
        if settings.validate:
            validate_image(path_a, required_short_side(config))
            validate_image(path_b, required_short_side(config))
        limit_a = limit_b = None
        if settings.equalize_size and not config.full_hd:
            limit_a, limit_b = pair_max_long_sides(upright_size(inspect_image(path_a)),
                                                   upright_size(inspect_image(path_b)))

        pre_a, seconds_a = self.preprocess(path_a, "A", settings, name_a, limit_a, orientation)
        pre_b, seconds_b = self.preprocess(path_b, "B", settings, name_b, limit_b, orientation,
                                           reference=pre_a.reference)
        result_a = self.detect(pre_a, "A", settings, seconds_a)
        result_b = self.detect(pre_b, "B", settings, seconds_b)
        comparison, change_map = self.compare(result_a, result_b, settings, force)
        return PairResult(a=result_a, b=result_b, comparison=comparison, change_map=change_map)

    def analyze_session(self, shots: Sequence[Tuple[str, str, str]], settings: Optional[PipelineSettings] = None,
                        force: bool = False, shot_table: Sequence[dict] = SHOTS) -> List[dict]:
        """The 10 shots of an inspection session (web interface).

        Args:
            shots: ``(shot_id, path_a, path_b)`` in upload order; must match
                ``shot_table`` exactly (:func:`src.m1_preprocessing.session.validate_session`).

        Returns:
            One ``{"toma", "estado", "motivo", "codigo", "resultado"}`` per
            shot: ``estado`` is ``"ok"`` or ``"rechazada"``; ``motivo`` the
            message for the user and ``codigo`` the error code (``None`` when
            ok); ``resultado`` the :class:`PairResult` (``None`` when rejected).

        Raises:
            ImageValidationError: ``code="sesion"`` when the shots are not the expected ones.
        """
        validate_session([shot_id for shot_id, _, _ in shots], shot_table)
        out = []
        for shot_id, path_a, path_b in shots:
            try:
                result = self.analyze_pair(path_a, path_b, settings, force=force,
                                           orientation=expected_orientation(shot_id, shot_table))
                out.append({"toma": shot_id, "estado": "ok", "motivo": None, "codigo": None, "resultado": result})
            except ImageValidationError as error:
                out.append({"toma": shot_id, "estado": "rechazada", "motivo": str(error), "codigo": error.code,
                            "resultado": None})
        return out
