"""Kiểm tra định dạng, dung lượng, tính hợp lệ và chuẩn hóa ảnh đầu vào."""

from io import BytesIO
from pathlib import Path
import uuid

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MIN_IMAGE_DIMENSION: int = 32


async def validate_and_load_image(
    file: UploadFile,
    max_upload_bytes: int,
) -> tuple[Image.Image, str]:
    """Đọc UploadFile, kiểm tra dung lượng/định dạng/ảnh lỗi và trả về ảnh RGB đã chuẩn EXIF."""
    filename = file.filename or "camera_capture.jpg"
    ext = Path(filename).suffix.lower() or ".jpg"
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Định dạng ảnh '{ext}' không được hỗ trợ. Chỉ chấp nhận: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File ảnh tải lên bị rỗng.",
        )
    if len(raw_bytes) > max_upload_bytes:
        max_mb = max_upload_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Dung lượng ảnh vượt quá giới hạn cho phép ({max_mb} MB).",
        )

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            width, height = rgb_img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Kích thước ảnh quá nhỏ ({width}x{height}px, tối thiểu {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px).",
                )
            return rgb_img, filename
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File không phải là ảnh hợp lệ hoặc đã bị hỏng ({exc}).",
        ) from exc


def save_uploaded_image(rgb_img: Image.Image, upload_dir: Path) -> str:
    """Lưu ảnh đã chuẩn hóa vào thư mục uploads/ với tên file duy nhất."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_name = f"{uuid.uuid4().hex}.jpg"
    rgb_img.save(upload_dir / saved_name, format="JPEG", quality=92)
    return saved_name
