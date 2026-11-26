"""Security tests: hostile or broken input files must be rejected cleanly.

The system has no login, database or network service (RNF01), so the attack
surface is the files a user uploads (two photos) and the labeled batches of the
evaluation mode. Every case here must end in a controlled rejection
(``ImageValidationError`` with a message for the user), never in an unhandled
exception, a file written outside its folder or memory exhaustion.
"""

from __future__ import annotations

import os
import struct
import zlib
from types import SimpleNamespace

import pytest
from PIL import Image

from src.m1_preprocessing.validation import ImageValidationError, validate_image


def _png_header_only(width: int, height: int) -> bytes:
    """A tiny PNG whose header declares ``width`` x ``height`` (decompression bomb)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00" * 1000))
            + chunk(b"IEND", b""))


# ------------------------------------------------------ disguised / broken files

@pytest.mark.parametrize("name, content, code", [
    ("vacio.jpg", b"", "ilegible"),
    ("texto.jpg", b"no soy una imagen", "ilegible"),
    ("script.png", b"#!/bin/sh\nrm -rf /\n", "ilegible"),
    ("pagina.jpg", b"<html><script>alert(1)</script></html>", "ilegible"),
    ("ejecutable.jpg", b"MZ\x90\x00" + b"\x00" * 200, "ilegible"),
    ("documento.png", b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n", "ilegible"),
])
def test_non_image_content_with_image_extension_is_rejected(tmp_path, name, content, code):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ImageValidationError) as error:
        validate_image(str(path))
    assert error.value.code == code


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF", "WEBP"])
def test_real_image_in_a_format_not_allowed_is_rejected_even_named_jpg(tmp_path, fmt):
    path = tmp_path / "foto.jpg"
    Image.new("RGB", (1200, 900)).save(path, fmt)
    with pytest.raises(ImageValidationError) as error:
        validate_image(str(path))
    assert error.value.code == "formato"


def test_jpg_cut_in_half_is_rejected(tmp_path):
    whole = tmp_path / "entera.jpg"
    Image.new("RGB", (1200, 900), (120, 60, 30)).save(whole, "JPEG")
    cut = tmp_path / "cortada.jpg"
    cut.write_bytes(whole.read_bytes()[:200])
    with pytest.raises(ImageValidationError):
        validate_image(str(cut))


def test_invalid_exif_orientation_is_ignored(tmp_path):
    path = tmp_path / "exif.jpg"
    image = Image.new("RGB", (1200, 900))
    exif = image.getexif()
    exif[0x0112] = 99
    image.save(path, "JPEG", exif=exif.tobytes())
    assert validate_image(str(path)).exif_orientation == 1


# ------------------------------------------------------------- resource exhaustion

@pytest.mark.parametrize("width, height", [(20000, 20000), (60000, 60000)])
def test_decompression_bomb_is_rejected_as_invalid_image(tmp_path, width, height):
    """A few hundred bytes that declare billions of bytes of pixels must not be decoded."""
    path = tmp_path / "bomba.png"
    path.write_bytes(_png_header_only(width, height))
    assert os.path.getsize(path) < 1000
    with pytest.raises(ImageValidationError) as error:
        validate_image(str(path))
    assert error.value.code in ("ilegible", "resolucion")


def test_extreme_aspect_ratio_is_rejected_by_size(tmp_path):
    path = tmp_path / "tira.png"
    Image.new("RGB", (60000, 10)).save(path, "PNG")
    with pytest.raises(ImageValidationError) as error:
        validate_image(str(path))
    assert error.value.code == "resolucion"


# ------------------------------------------------------------------ uploaded names

@pytest.mark.parametrize("name", [
    "../../fuera.jpg",
    "..\\..\\fuera.jpg",
    "C:\\Windows\\System32\\fuera.jpg",
    "/etc/fuera.jpg",
    "carpeta/../../fuera.jpg",
])
def test_uploaded_file_name_cannot_write_outside_its_folder(tmp_path, name):
    from src.app.streamlit_app_v2 import save_upload
    folder = tmp_path / "subidas" / "A"
    upload = SimpleNamespace(name=name, getbuffer=lambda: b"datos")
    path = save_upload(upload, str(folder))
    assert os.path.dirname(os.path.abspath(path)) == os.path.abspath(folder)
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["fuera.jpg"]


def test_photos_a_and_b_with_the_same_name_do_not_overwrite_each_other(tmp_path):
    from src.app.streamlit_app_v2 import save_upload
    path_a = save_upload(SimpleNamespace(name="foto.jpg", getbuffer=lambda: b"antes"), str(tmp_path / "A"))
    path_b = save_upload(SimpleNamespace(name="foto.jpg", getbuffer=lambda: b"despues"), str(tmp_path / "B"))
    assert path_a != path_b
    with open(path_a, "rb") as a, open(path_b, "rb") as b:
        assert (a.read(), b.read()) == (b"antes", b"despues")
