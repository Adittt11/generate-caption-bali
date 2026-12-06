"""Validate and decode multipart image uploads."""
from io import BytesIO

from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from .exceptions import ApiException

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


async def read_image(image: UploadFile) -> Image.Image:
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise ApiException(400, "File gambar kosong.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ApiException(413, "Ukuran gambar maksimal 10 MB.")
    try:
        with Image.open(BytesIO(content)) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        raise ApiException(415, "Input harus berupa file gambar yang valid.") from error
