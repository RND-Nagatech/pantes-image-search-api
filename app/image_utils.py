from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings


class ImageValidationError(ValueError):
    pass


PREPROCESSING_VERSION = "center-crop-86-single-v2"
MAX_IMAGE_PIXELS = 25_000_000


def validate_image_upload(filename: str | None, data: bytes) -> None:
    if not filename:
        raise ImageValidationError("Filename is required")

    if len(data) > settings.max_upload_size_mb * 1024 * 1024:
        raise ImageValidationError(f"File exceeds {settings.max_upload_size_mb} MB")

    lowered = filename.lower()
    if not lowered.endswith(settings.allowed_image_extensions):
        raise ImageValidationError(
            f"Unsupported extension. Allowed: {', '.join(settings.allowed_image_extensions)}"
        )


def load_image_from_bytes(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as image:
            return prepare_image(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageValidationError("Invalid image payload") from exc


def prepare_image(image: Image.Image) -> Image.Image:
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ImageValidationError("Image resolution is too large")
    image = ImageOps.exif_transpose(image).convert("RGB")
    return center_crop(image, 0.86)


def center_crop(image: Image.Image, ratio: float) -> Image.Image:
    width, height = image.size
    crop_width = max(1, round(width * ratio))
    crop_height = max(1, round(height * ratio))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))
