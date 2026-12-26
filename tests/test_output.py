"""Default still export is WebP at quality 90."""

from PIL import Image

from upscaler import output


def test_save_writes_webp_quality_default(tmp_path):
    img = Image.new("RGB", (32, 24), (20, 80, 160))
    path = output.save(img, tmp_path / "shot")
    assert path.suffix == ".webp"
    with Image.open(path) as saved:
        assert saved.format == "WEBP"
        assert saved.size == (32, 24)


def test_explicit_png_path_stays_png(tmp_path):
    img = Image.new("RGBA", (16, 16), (255, 0, 0, 128))
    path = output.save(img, tmp_path / "cut.png")
    assert path.suffix == ".png"
    with Image.open(path) as saved:
        assert saved.format == "PNG"
        assert saved.mode == "RGBA"


def test_webp_keeps_transparency(tmp_path):
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    path = output.save(img, tmp_path / "cut.webp")
    with Image.open(path) as saved:
        assert saved.format == "WEBP"
        assert "A" in saved.convert("RGBA").getbands()
        assert saved.convert("RGBA").getpixel((0, 0))[3] < 10


def test_encode_returns_webp_bytes():
    data, ext = output.encode(Image.new("RGB", (12, 8), "navy"))
    assert ext == ".webp"
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
