"""M1 v2: Full HD, photometry, session checks, vehicle mask and the training transform.

The vehicle models are replaced by a fake segmenter, so these tests need no weights.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from src.m1_preprocessing import full_hd as fhd
from src.m1_preprocessing import photometry
from src.m1_preprocessing.pipeline import (INFERENCE_CONFIG, TRAINING_CONFIG, PreprocessConfig,
                                           preprocess_file, required_short_side, run_m1)
from src.m1_preprocessing.session import SHOTS, validate_session
from src.m1_preprocessing.torch_transform import PreprocessTransform, transform_target
from src.m1_preprocessing.validation import ImageValidationError
from src.m1_preprocessing.vehicle_seg.segmenter import SegmentationResult

GRAY_BGR = (104, 116, 124)


def _scene(h, w, box=None):
    """Bluish background with a red 'car' rectangle (BGR)."""
    image = np.full((h, w, 3), (160, 120, 90), np.uint8)
    x1, y1, x2, y2 = box or (w // 4, h // 3, 3 * w // 4, 2 * h // 3)
    image[y1:y2, x1:x2] = (40, 40, 200)
    return image


class FakeSegmenter:
    """Detects the red rectangle as a car; its mask is the red pixels."""

    def __init__(self, found=True):
        self.found = found

    def _red(self, rgb):
        return (rgb[..., 0] > 150) & (rgb[..., 2] < 100)

    def detect(self, rgb):
        if not self.found:
            return []
        ys, xs = np.nonzero(self._red(rgb))
        return [{"box": (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
                 "score": 0.99, "label": "car", "mask": self._red(rgb).astype(np.float32)}]

    def segment(self, rgb, dets):
        x1, y1, x2, y2 = (int(round(v)) for v in dets[0]["box"])
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[y1:y2, x1:x2] = 255
        return SegmentationResult(mask, dets, gated=True)


def _save(path, image_bgr):
    Image.fromarray(image_bgr[:, :, ::-1]).save(path, format="PNG")
    return str(path)


# ------------------------------------------------------------------------ Full HD
@pytest.mark.parametrize("shape, size", [((3000, 4000), (1920, 1080)), ((4000, 3000), (1080, 1920)),
                                         ((667, 1000), (1920, 1080)), ((1195, 896), (1080, 1920)),
                                         ((640, 640), (1080, 1080)), ((2000, 2000), (1080, 1080))])
def test_full_hd_size_follows_the_orientation(shape, size):
    params = fhd.plan(shape, framing="full")
    assert tuple(params["tam_salida"]) == size
    out = fhd.apply_plan(np.zeros(shape + (3,), np.uint8), params)
    assert out.shape[:2] == size[::-1]


def test_orientation_is_inferred_from_the_longer_side():
    assert fhd.orientation_from_size(3000, 4000) == "vertical"
    assert fhd.orientation_from_size(4000, 3000) == "horizontal"
    assert fhd.orientation_from_size(640, 640) == "cuadrada"
    assert fhd.fhd_size("cuadrada") == (1080, 1080)


def test_square_photo_fills_the_square_frame_without_bands():
    params = fhd.plan((640, 640), framing="full")
    assert params["orientacion"] == "cuadrada" and not params["bandas"]
    assert params["escala"] == pytest.approx(1080 / 640)


def test_full_hd_never_distorts():
    params = fhd.plan((1000, 3000), framing="full")
    m = np.array(params["afin_original_a_salida"])
    assert m[0, 0] == pytest.approx(m[1, 1]) and m[0, 1] == m[1, 0] == 0


def test_full_framing_keeps_every_box_inside():
    params = fhd.plan((667, 1000), framing="full")
    boxes = fhd.transform_boxes(np.array([[0, 0, 1000, 667]]), params)[0]
    assert boxes[0] >= 0 and boxes[2] <= 1920 and boxes[3] - boxes[1] == pytest.approx(1080, abs=0.5)


def test_vehicle_framing_fills_the_frame_and_keeps_the_car():
    box = (1500, 1200, 2500, 2000)
    params = fhd.plan((3000, 4000), box, framing="vehicle")
    assert not params["bandas"] and params["encuadre"] == "vehicle"
    out = fhd.transform_boxes(np.array([box]), params)[0]
    assert out[0] > 0 and out[1] > 0 and out[2] < 1920 and out[3] < 1080


def test_upscale_threshold_is_two():
    assert fhd.MAX_UPSCALE == 2.0
    assert required_short_side(TRAINING_CONFIG) == 540
    assert required_short_side(PreprocessConfig()) == 800


# --------------------------------------------------------------------- photometry
def test_white_balance_neutralizes_a_color_cast():
    image = np.full((50, 50, 3), (100, 120, 160), np.uint8)
    image[::2] = (60, 70, 100)
    out, gains = photometry.white_balance(image, strength=1.0)
    means = out.reshape(-1, 3).mean(0)
    assert np.ptp(means) < np.ptp(image.reshape(-1, 3).mean(0))


def test_auto_gamma_brightens_only_dark_images():
    dark = np.full((20, 20, 3), 30, np.uint8)
    out, gamma = photometry.auto_gamma(dark)
    assert gamma < 1 and out.mean() > dark.mean()
    bright = np.full((20, 20, 3), 180, np.uint8)
    assert photometry.auto_gamma(bright)[1] == 1.0


def test_flat_background_only_changes_the_background():
    image = _scene(100, 100)
    mask = np.zeros((100, 100), np.uint8)
    mask[30:70, 30:70] = 255
    out = photometry.flat_background(image, mask, dilate=0, feather=0)
    assert tuple(out[0, 0]) == GRAY_BGR
    assert np.array_equal(out[40:60, 40:60], image[40:60, 40:60])


def test_histogram_matching_brings_b_to_a():
    a = np.full((60, 60, 3), 150, np.uint8)
    b = np.full((60, 60, 3), 90, np.uint8)
    out = photometry.match_histogram(b, None, a, None)
    assert abs(int(out.mean()) - 150) <= 3


# ------------------------------------------------------------------------ session
def test_session_shots_are_sides_then_front_and_rear():
    assert [s["id"] for s in SHOTS] == ["I1", "I2", "I3", "D1", "D2", "D3", "F", "T"]
    assert all("orientacion" not in s for s in SHOTS)


def test_session_rejects_missing_or_unordered_shots():
    ids = [s["id"] for s in SHOTS]
    validate_session(ids)
    with pytest.raises(ImageValidationError, match="8 tomas"):
        validate_session(ids[:7])
    with pytest.raises(ImageValidationError) as error:
        validate_session([ids[1], ids[0]] + ids[2:])
    assert error.value.code == "sesion"


# ------------------------------------------------------------------------ run_m1
def test_training_config_gives_full_hd_without_vehicle_nor_background():
    out = run_m1(_scene(667, 1000), TRAINING_CONFIG)
    assert out.image.shape == (1080, 1920, 3) and out.mask is None
    names = [s["nombre"] for s in out.steps]
    assert names == ["balance_blancos", "full_hd", "clahe"]


def test_inference_config_masks_the_car_and_grays_the_background():
    image = _scene(1600, 1200, box=(300, 500, 900, 1100))
    out = run_m1(image, INFERENCE_CONFIG, segmenter=FakeSegmenter(), validate=True)
    assert out.image.shape == (1920, 1080, 3)
    assert out.mask is not None and out.mask.shape == (1920, 1080)
    assert tuple(out.image[5, 5]) == GRAY_BGR
    names = [s["nombre"] for s in out.steps]
    assert names == ["deteccion_vehiculo", "balance_blancos", "full_hd", "mascara_vehiculo", "clahe", "fondo_plano"]


def test_photo_without_vehicle_is_rejected_when_validating():
    with pytest.raises(ImageValidationError) as error:
        run_m1(_scene(1600, 1200), INFERENCE_CONFIG, segmenter=FakeSegmenter(found=False), validate=True)
    assert error.value.code == "sin_vehiculo"
    out = run_m1(_scene(1600, 1200), INFERENCE_CONFIG, segmenter=FakeSegmenter(found=False))
    assert out.mask is None and out.warnings


def test_too_small_photo_is_rejected_and_small_one_is_enlarged(tmp_path):
    config = replace(TRAINING_CONFIG, clahe=False)
    with pytest.raises(ImageValidationError) as error:
        preprocess_file(_save(tmp_path / "tiny.png", _scene(500, 700)), config)
    assert error.value.code == "resolucion"
    result = preprocess_file(_save(tmp_path / "small.png", _scene(720, 1280)), config)
    assert (result.metadata["width"], result.metadata["height"]) == (1920, 1080)
    assert any("amplió" in w for w in result.metadata["advertencias"])


def test_file_orientation_decides_the_frame(tmp_path):
    for shape, size in (((1080, 1920), (1920, 1080)), ((1920, 1080), (1080, 1920)), ((1200, 1200), (1080, 1080))):
        result = preprocess_file(_save(tmp_path / f"{shape[0]}x{shape[1]}.png", _scene(*shape)), TRAINING_CONFIG)
        assert (result.metadata["width"], result.metadata["height"]) == size


def test_pair_b_is_matched_to_a():
    config = replace(INFERENCE_CONFIG, clahe=False, flat_background=False, white_balance=False)
    a = run_m1(_scene(1600, 1200), config, segmenter=FakeSegmenter())
    b_image = (_scene(1600, 1200).astype(np.float32) * 0.6).astype(np.uint8)
    b_image[..., 2] = np.where(b_image[..., 2] > 100, 200, b_image[..., 2])  # keep the fake car detectable
    b = run_m1(b_image, config, segmenter=FakeSegmenter(), reference=a.reference)
    assert "especificacion_histograma" in [s["nombre"] for s in b.steps]


# ------------------------------------------------------------ training transform
def test_transform_target_moves_boxes_masks_and_areas():
    params = fhd.plan((500, 1000), framing="full")
    masks = torch.zeros((1, 500, 1000), dtype=torch.uint8)
    masks[0, 100:200, 300:500] = 1
    target = {"boxes": torch.tensor([[300.0, 100.0, 500.0, 200.0]]), "area": torch.tensor([20000.0]),
              "masks": masks, "labels": torch.tensor([1])}
    out = transform_target(target, params)
    s = params["escala"]
    assert out["masks"].shape == (1, 1080, 1920)
    ys, xs = np.nonzero(out["masks"][0].numpy())
    box = out["boxes"][0].numpy()
    assert abs(xs.min() - box[0]) <= 1.5 and abs(ys.min() - box[1]) <= 1.5
    assert out["area"][0].item() == pytest.approx(20000 * s * s)


def test_training_transform_outputs_full_hd_tensor_and_target():
    image = torch.from_numpy(_scene(400, 600)[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
    target = {"boxes": torch.tensor([[150.0, 133.0, 450.0, 266.0]]), "area": torch.tensor([39900.0]),
              "labels": torch.tensor([1])}
    out_image, out_target = PreprocessTransform(TRAINING_CONFIG, "m1_v2")(image, target)
    assert tuple(out_image.shape) == (3, 1080, 1920)
    assert out_target["boxes"][0, 3] <= 1080


def test_letterbox_bands_stay_flat_after_clahe():
    out = run_m1(_scene(667, 1000), TRAINING_CONFIG)  # 3:2 photo in a 16:9 frame -> bands left and right
    params = out.full_hd
    assert params["bandas"]
    band = out.image[:, :int(params["afin_original_a_salida"][0][2]) - 2]
    assert band.size and (band == np.array(GRAY_BGR, np.uint8)).all()
