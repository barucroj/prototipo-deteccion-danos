"""Size rules of the web interface: "Calidad Full HD" on, and the x2 enlargement limit when off."""

import numpy as np
import pytest
from PIL import Image

from src.m1_preprocessing.pipeline import APP_CONFIG, validate_file
from src.m1_preprocessing.validation import ImageValidationError, full_hd_problem, validate_full_hd


def _save(path, width, height, orientation=None):
    image = Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8))
    kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        kwargs["exif"] = exif
    image.save(path, format="JPEG", **kwargs)
    return str(path)


@pytest.mark.parametrize("width, height", [(1920, 1080), (1080, 1920), (4000, 3000), (3000, 4000), (1080, 1080)])
def test_full_hd_quality_accepts_photos_of_at_least_full_hd(width, height):
    assert full_hd_problem(width, height, strict=True, max_upscale=2.0) is None


@pytest.mark.parametrize("width, height", [(1919, 1080), (1920, 1079), (1080, 1919), (1600, 1200), (1079, 1079)])
def test_full_hd_quality_rejects_smaller_photos(width, height):
    assert "menor a Full HD" in full_hd_problem(width, height, strict=True, max_upscale=2.0)


def test_orientation_follows_the_longest_side():
    # 1200x1920 is vertical: it is compared with 1080x1920, not with 1920x1080.
    assert full_hd_problem(1200, 1920, strict=True, max_upscale=2.0) is None
    assert "1080×1920" in full_hd_problem(1000, 1920, strict=True, max_upscale=2.0)


@pytest.mark.parametrize("width, height", [(1600, 1200), (961, 541), (1280, 720)])
def test_without_full_hd_quality_enlargements_under_x2_pass(width, height):
    assert full_hd_problem(width, height, strict=False, max_upscale=2.0) is None


@pytest.mark.parametrize("width, height", [(960, 540), (540, 960), (800, 450), (640, 480)])
def test_without_full_hd_quality_enlargements_of_x2_or_more_are_rejected(width, height):
    assert "×2" in full_hd_problem(width, height, strict=False, max_upscale=2.0)


def test_exif_rotation_decides_the_orientation(tmp_path):
    # Stored 1920x1080 but rotated by EXIF (6): the user sees a 1080x1920 vertical photo, which is Full HD.
    info = validate_full_hd(_save(tmp_path / "r.jpg", 1920, 1080, orientation=6), strict=True, max_upscale=2.0)
    assert (info.width, info.height) == (1920, 1080)


def test_app_config_checks_full_hd_on_the_file(tmp_path):
    validate_file(_save(tmp_path / "ok.jpg", 1920, 1080), APP_CONFIG)
    with pytest.raises(ImageValidationError) as error:
        validate_file(_save(tmp_path / "small.jpg", 1600, 1200), APP_CONFIG)
    assert error.value.code == "resolucion" and "small.jpg" in str(error.value)
