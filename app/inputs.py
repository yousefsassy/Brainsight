"""Local format checks. Page renders never enter the inference path."""

import io
import subprocess

import numpy as np
from PIL import Image


def read_slice(data: bytes) -> np.ndarray:
    from brainsight.inference import read_mri_tiff

    with Image.open(io.BytesIO(data), formats=["TIFF", "PNG"]) as im:
        if im.size != (256, 256) or im.mode != "RGB" or getattr(im, "is_animated", False):
            raise ValueError("Expected one 256 × 256 slice with three 8-bit channels.")
        if im.format == "TIFF":
            if im.tag_v2.get(258) != (8, 8, 8):
                raise ValueError("Only 8-bit MRI channels are supported.")
            return read_mri_tiff(io.BytesIO(data))
        if data[24:26] != bytes([8, 2]):
            raise ValueError("Use a lossless 8-bit, three-channel PNG.")
        return np.asarray(im)


def pdf_preview(data: bytes) -> bytes | None:
    """Optional Poppler preview, first page only, no disk or shell."""
    if not data.startswith(b"%PDF-"):
        return None
    try:
        return subprocess.run(
            ["pdftoppm", "-f", "1", "-l", "1", "-singlefile", "-scale-to", "640", "-png", "-"],
            input=data,
            capture_output=True,
            timeout=4,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
