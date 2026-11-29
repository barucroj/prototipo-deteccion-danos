"""Shared fixtures for the system tests (integration and acceptance).

They run the real models (``car_parts/v3_mix`` and ``damage/v2``) on real
pairs of ``batch_final``. Everything is skipped when the checkpoints, the
photos or a CUDA GPU are missing, so the rest of the suite still runs on any
machine.
"""

from __future__ import annotations

import os

import pytest

from src.pipeline.orchestrator import DEFAULT_DAMAGE_CHECKPOINT, DEFAULT_PARTS_CHECKPOINT, PipelineSettings
from system_pairs import PAIR_CLEAN, PAIR_WITH_NEW, pair_paths


def pytest_collection_modifyitems(items):
    """Run the command-line test first: it starts a second process that loads both
    models again, and next to this process with the models and several 12 MP results
    in memory it ran out of RAM (cv2 OutOfMemoryError in SIFT, 16 GB laptop)."""
    items.sort(key=lambda item: item.name != "test_command_line_runs_the_whole_chain")


def _missing() -> str:
    for path in (DEFAULT_PARTS_CHECKPOINT, DEFAULT_DAMAGE_CHECKPOINT, *pair_paths(PAIR_WITH_NEW),
                 *pair_paths(PAIR_CLEAN)):
        if not os.path.isfile(path):
            return f"falta {path}"
    import torch
    if not torch.cuda.is_available():
        return "no hay GPU CUDA"
    return ""


@pytest.fixture(scope="session")
def pipeline():
    reason = _missing()
    if reason:
        pytest.skip(reason)
    from src.pipeline.orchestrator import PairPipeline
    return PairPipeline.from_checkpoints()


@pytest.fixture(scope="session")
def official_settings() -> PipelineSettings:
    """Configuration of the reported results: defaults, comparison forced by the caller."""
    return PipelineSettings()


@pytest.fixture(scope="session")
def result_with_new(pipeline, official_settings):
    return pipeline.analyze_pair(*pair_paths(PAIR_WITH_NEW), official_settings, force=True)


@pytest.fixture(scope="session")
def result_clean(pipeline, official_settings):
    return pipeline.analyze_pair(*pair_paths(PAIR_CLEAN), official_settings, force=True)
