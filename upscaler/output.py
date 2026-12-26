"""Default still-image export: WebP at quality 90.

Processed photos are written as WebP unless the output path names another
format. Quality 90 is the encoder setting for WebP and the other lossy
formats. WebP keeps an alpha channel, so cut-outs stay transparent. A side
longer than 16383 px cannot be stored as WebP; those files are written as PNG
instead, and the path that was actually written is returned.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

QUALITY = 90
EXT = ".webp"
FORMAT = "WEBP"
WEBP_MAX_EDGE = 16383

# Formats that cannot store an alpha channel.
_NO_ALPHA = {".jpg", ".jpeg", ".bmp", ".ppm", ".pcx"}
_LOSSY = {".jpg", ".jpeg", ".webp", ".avif", ".heic", ".heif"}


def default_path(directory: Path, stem: str) -> Path:
    """``directory / stem.webp`` — the name used when the caller gave no file."""
    return Path(directory) / f"{stem}{EXT}"


def _suffix_for(img: Image.Image, suffix: str) -> str:
    if suffix == ".webp" and max(img.size) > WEBP_MAX_EDGE:
        return ".png"
    return suffix


def _prepare(img: Image.Image, suffix: str) -> Image.Image:
    if suffix in _NO_ALPHA:
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.split()[-1])
            return flat
        if img.mode != "RGB":
            return img.convert("RGB")
        return img
    if img.mode == "P":
        return img.convert("RGBA")
    return img


def save(img: Image.Image, path: "str | Path", quality: int = QUALITY) -> Path:
    """Write ``img`` to ``path`` and return the path that was written.

    A missing extension becomes ``.webp``. Lossy formats use ``quality``
    (default 90). If the image is too large for WebP, the file is written as
    PNG and the returned path ends in ``.png``.
    """
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(EXT)
    suffix = _suffix_for(img, path.suffix.lower())
    if suffix != path.suffix.lower():
        path = path.with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    prepared = _prepare(img, suffix)
    kwargs: dict = {}
    if suffix in _LOSSY:
        kwargs["quality"] = int(quality)
    if suffix == ".webp":
        prepared.save(path, FORMAT, **kwargs)
    elif suffix in (".jpg", ".jpeg"):
        prepared.save(path, "JPEG", **kwargs)
    else:
        prepared.save(path, **kwargs)
    return path


def encode(img: Image.Image, quality: int = QUALITY) -> "tuple[bytes, str]":
    """Encode ``img`` as WebP quality 90, or PNG when WebP cannot hold it.

    Returns ``(bytes, extension)`` where extension includes the leading dot.
    """
    suffix = _suffix_for(img, EXT)
    prepared = _prepare(img, suffix)
    buf = io.BytesIO()
    if suffix == ".webp":
        prepared.save(buf, FORMAT, quality=int(quality))
    else:
        prepared.save(buf, "PNG")
    return buf.getvalue(), suffix
