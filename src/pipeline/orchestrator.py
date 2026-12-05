"""Pasa un par de renta A/B por M1 -> M2 -> M3 -> M4 cargando cada modelo una vez.

:class:`PairPipeline` guarda las Mask R-CNN de partes y daños; la interfaz web
crea una y la reutiliza en cada par.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.m1_preprocessing.pipeline import (PreprocessConfig, PreprocessResult, preprocess_file,
                                           validate_file)
from src.m1_preprocessing.pair_size import pair_max_long_sides, upright_size
from src.m1_preprocessing.session import SHOTS, validate_session
from src.m1_preprocessing.validation import ImageValidationError, inspect_image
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
#: Modelo de partes reentrenado con imágenes M1 v2 (car_parts/v4_mix_m1v2); el anterior era car_parts/v3_mix.
DEFAULT_PARTS_CHECKPOINT = os.path.join(PROJECT_ROOT, "models", "checkpoints", "car_parts", "v4_mix_m1v2",
                                        "best_model.pth")
DEFAULT_DAMAGE_CHECKPOINT = os.path.join(PROJECT_ROOT, "models", "checkpoints", "damage", "v2", "best_model.pth")


@dataclass(frozen=True)
class PipelineSettings:
    """Lo que el usuario puede cambiar entre dos corridas sin recargar los modelos.

    Argumentos:
        preprocess: Pasos ópticos de M1. Los checkpoints actuales se entrenaron
            con imágenes crudas, así que por defecto aquí no se aplica ningún paso.
            Los modelos reentrenados con ``--preprocess m1_v2`` usan
            :data:`src.m1_preprocessing.pipeline.INFERENCE_CONFIG`.
        validate: Exige el tamaño de imagen (lado corto de 800 px; con Full HD, al
            menos Full HD con ``require_full_hd`` o una ampliación menor a x2) y,
            con el paso de vehículo, que haya un vehículo.
        equalize_size: Reduce la foto mayor del par al lado largo de la otra (M1,
            :mod:`src.m1_preprocessing.pair_size`); activo por defecto. No hace
            falta con Full HD, que ya da a ambas fotos el mismo tamaño.
        merge: Fusión de daños del mismo tipo en la misma región (M3); activa por defecto.
        hysteresis_threshold: Umbral bajo de la histéresis de M4: un daño de una
            foto se busca entre las detecciones de la otra hasta esta confianza
            antes de llamarlo nuevo o no visible (:mod:`src.m4_comparison.damages`).
            ``None`` la apaga; igual o mayor a ``damage_threshold`` no tiene efecto.
    """

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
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
    """Una foto del par tras M1 y M3.

    Argumentos:
        image: La imagen BGR que vieron los detectores (tras M1).
        metadata: Metadatos de M1 (archivo de origen, tamaño, transformaciones).
        analysis: Resultado de M3 (reporte + máscaras).
        seconds: Tiempo real de M1 y de M2+M3, ``{"m1": .., "m2_m3": ..}``.
        support: Detecciones entre el umbral de histéresis y el de daño; solo las
            usa M4 como parejas. ``None`` sin histéresis.
        vehicle_mask: Máscara del vehículo de M1 (uint8 {0, 255}), si M1 la calculó.
    """

    image: np.ndarray
    metadata: dict
    analysis: ImageAnalysis
    seconds: Dict[str, float]
    support: Optional[ImageAnalysis] = None
    vehicle_mask: Optional[np.ndarray] = None


@dataclass
class PairResult:
    """Ambas imágenes más el reporte M4 y su mapa de cambios (BGR, dibujado sobre B).

    ``change_map`` es ``None`` si el par no pasó la verificación de vista.
    """

    a: ImageResult
    b: ImageResult
    comparison: dict
    change_map: Optional[np.ndarray]

    def to_json(self) -> dict:
        """Registro serializable a JSON de todo el par (sin máscaras ni píxeles)."""
        return {
            "A": {"m1": self.a.metadata, "m3": self.a.analysis.report, "segundos": self.a.seconds},
            "B": {"m1": self.b.metadata, "m3": self.b.analysis.report, "segundos": self.b.seconds},
            "m4": self.comparison,
        }


class PairPipeline:
    """El orquestador. Recibe modelos ya cargados o los construye con :meth:`from_checkpoints`."""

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
                   max_long_side: Optional[int] = None,
                   reference=None) -> Tuple[PreprocessResult, float]:
        """M1 sobre un archivo de foto; devuelve el resultado y su tiempo real en segundos.

        Lanza:
            ImageValidationError: si M1 rechaza el archivo.
        """
        start = time.perf_counter()
        pre = preprocess_file(path, settings.preprocess, validate=settings.validate,
                              max_long_side=max_long_side, reference=reference,
                              label=f"Foto {label}" + (f" ({file_name})" if file_name else ""))
        if file_name:
            pre.metadata["archivo"] = file_name
        return pre, time.perf_counter() - start

    def detect(self, pre: PreprocessResult, label: str, settings: PipelineSettings,
               m1_seconds: float = 0.0) -> ImageResult:
        """M2+M3 sobre una imagen que ya pasó por M1."""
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
                      file_name: Optional[str] = None, max_long_side: Optional[int] = None) -> ImageResult:
        """M1 y luego M2+M3 sobre un archivo de foto.

        Argumentos:
            max_long_side: Límite de lado largo que fija :meth:`analyze_pair` para
                igualar A y B; ``None`` conserva el tamaño.

        Lanza:
            ImageValidationError: si M1 rechaza el archivo.
        """
        pre, m1_seconds = self.preprocess(path, label, settings, file_name, max_long_side)
        return self.detect(pre, label, settings, m1_seconds)

    def compare(self, result_a: ImageResult, result_b: ImageResult, settings: PipelineSettings,
                force: bool = False) -> Tuple[dict, Optional[np.ndarray]]:
        """M4 sobre dos imágenes analizadas: verificación de vista, reporte y mapa de cambios.

        Argumentos:
            force: Compara aunque falle la verificación de vista. Se registra en el reporte.

        Devuelve:
            El reporte M4 y el mapa de cambios (``None`` en un par bloqueado).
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
                     force: bool = False) -> PairResult:
        """Ambas fotos de una renta por todos los módulos.

        Los dos archivos pasan por M1 antes de correr cualquier detector, así una
        foto B rechazada no cuesta una inferencia sobre A. Con ``equalize_size``
        (y sin Full HD) la foto mayor se reduce al lado largo de la otra. Con
        ``match_pair`` B se iguala al histograma de A.
        """
        settings = settings or PipelineSettings()
        config = settings.preprocess
        if settings.validate:
            validate_file(path_a, config)
            validate_file(path_b, config)
        limit_a = limit_b = None
        if settings.equalize_size and not config.full_hd:
            limit_a, limit_b = pair_max_long_sides(upright_size(inspect_image(path_a)),
                                                   upright_size(inspect_image(path_b)))

        pre_a, seconds_a = self.preprocess(path_a, "A", settings, name_a, limit_a)
        pre_b, seconds_b = self.preprocess(path_b, "B", settings, name_b, limit_b, reference=pre_a.reference)
        result_a = self.detect(pre_a, "A", settings, seconds_a)
        result_b = self.detect(pre_b, "B", settings, seconds_b)
        comparison, change_map = self.compare(result_a, result_b, settings, force)
        return PairResult(a=result_a, b=result_b, comparison=comparison, change_map=change_map)

    def analyze_session(self, shots: Sequence[Tuple[str, str, str]], settings: Optional[PipelineSettings] = None,
                        force: bool = False, shot_table: Sequence[dict] = SHOTS) -> List[dict]:
        """Las 8 tomas de una sesión de inspección (interfaz web).

        Argumentos:
            shots: ``(shot_id, path_a, path_b)`` en orden de carga; deben coincidir
                exactamente con ``shot_table``
                (:func:`src.m1_preprocessing.session.validate_session`).

        Devuelve:
            Un ``{"toma", "estado", "motivo", "codigo", "resultado"}`` por toma:
            ``estado`` es ``"ok"`` o ``"rechazada"``; ``motivo`` el mensaje para el
            usuario y ``codigo`` el código de error (``None`` si ok); ``resultado``
            el :class:`PairResult` (``None`` si se rechazó).

        Lanza:
            ImageValidationError: ``code="sesion"`` si las tomas no son las esperadas.
        """
        validate_session([shot_id for shot_id, _, _ in shots], shot_table)
        out = []
        for shot_id, path_a, path_b in shots:
            try:
                result = self.analyze_pair(path_a, path_b, settings, force=force)
                out.append({"toma": shot_id, "estado": "ok", "motivo": None, "codigo": None, "resultado": result})
            except ImageValidationError as error:
                out.append({"toma": shot_id, "estado": "rechazada", "motivo": str(error), "codigo": error.code,
                            "resultado": None})
        return out
