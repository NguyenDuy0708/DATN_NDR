"""Các REST API endpoints cho hệ thống nhận diện rau Việt Nam."""

import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.app.core.config import PROJECT_ROOT, Settings, get_settings
from backend.app.core.database import get_db
from backend.app.schemas.schemas import (
    HealthResponse,
    HistoryItemOut,
    PredictionResponse,
    TopPredictionItem,
    VegetableOut,
)
from backend.app.services.history_service import (
    create_prediction_history,
    delete_history_item,
    get_vegetable_by_key,
    list_all_vegetables,
    list_recent_history,
)
from backend.app.services.image_validator import save_uploaded_image, validate_and_load_image
from backend.app.services.model_service import ModelInferenceService

router = APIRouter(prefix="/api/v1", tags=["Vegetable Classification API"])


def get_model_service(request: Request) -> ModelInferenceService:
    """Lấy singleton ModelInferenceService đã nạp ở app.state."""
    return request.app.state.model_service


@router.get("/health", response_model=HealthResponse)
def health_check(
    request: Request,
    db: Session = Depends(get_db),
) -> HealthResponse:
    """Kiểm tra trạng thái hoạt động của mô hình AI và kết nối MySQL."""
    model_service: ModelInferenceService = request.app.state.model_service
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except SQLAlchemyError:
        db_ok = False

    return HealthResponse(
        status="ok" if (model_service.is_loaded and db_ok) else "degraded",
        model_loaded=model_service.is_loaded,
        model_name=model_service.model_name,
        device=str(model_service.device) if model_service.is_loaded else None,
        num_classes=len(model_service.class_names),
        confidence_threshold=model_service.confidence_threshold,
        database_connected=db_ok,
    )


@router.get("/vegetables", response_model=list[VegetableOut])
def get_vegetables(db: Session = Depends(get_db)) -> list[VegetableOut]:
    """Lấy danh sách 15 loại rau phổ biến và thông tin chi tiết."""
    return list_all_vegetables(db)


@router.get("/vegetables/{class_key}", response_model=VegetableOut)
def get_vegetable_detail(class_key: str, db: Session = Depends(get_db)) -> VegetableOut:
    """Xem thông tin chi tiết của một loại rau theo class_key."""
    veg = get_vegetable_by_key(db, class_key)
    if veg is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy loại rau có mã '{class_key}'.",
        )
    return veg


@router.post("/predict", response_model=PredictionResponse)
async def predict_vegetable(
    file: UploadFile = File(...),
    source_type: str = Form("upload"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    model_service: ModelInferenceService = Depends(get_model_service),
) -> PredictionResponse:
    """Nhận ảnh từ thiết bị/camera, kiểm tra hợp lệ, suy luận AI và lưu lịch sử."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mô hình AI chưa sẵn sàng.",
        )

    normalized_source = source_type if source_type in ("upload", "camera") else "upload"
    rgb_img, _ = await validate_and_load_image(file, max_upload_bytes=settings.max_upload_bytes)
    saved_filename = save_uploaded_image(rgb_img, settings.upload_dir)
    image_url = f"/uploads/{saved_filename}"

    prediction = model_service.predict(rgb_img, top_k=3)

    vegetable = None
    if prediction["is_confident"]:
        vegetable = get_vegetable_by_key(db, prediction["predicted_class"])

    history_record = create_prediction_history(
        db,
        image_filename=saved_filename,
        image_url=image_url,
        prediction=prediction,
        vegetable=vegetable,
        source_type=normalized_source,
    )

    return PredictionResponse(
        status=prediction["status"],
        is_confident=prediction["is_confident"],
        message=prediction["message"],
        predicted_class=prediction["predicted_class"],
        predicted_name_vi=prediction["predicted_name_vi"],
        confidence=prediction["confidence"],
        confidence_threshold=prediction["confidence_threshold"],
        top_predictions=[TopPredictionItem(**item) for item in prediction["top_predictions"]],
        vegetable=VegetableOut.model_validate(vegetable) if vegetable is not None else None,
        model_name=prediction["model_name"],
        inference_time_ms=prediction["inference_time_ms"],
        image_url=image_url,
        history_id=history_record.id,
    )


@router.get("/history", response_model=list[HistoryItemOut])
def get_prediction_history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[HistoryItemOut]:
    """Lấy danh sách lịch sử các lần nhận diện gần đây."""
    records = list_recent_history(db, limit=limit)
    results: list[HistoryItemOut] = []
    for rec in records:
        top_items = [TopPredictionItem(**item) for item in (rec.top_predictions_json or [])]
        name_vi = (
            rec.vegetable.name_vi
            if rec.vegetable is not None
            else ("Không xác định" if not rec.is_confident else rec.predicted_class)
        )
        results.append(
            HistoryItemOut(
                id=rec.id,
                image_url=rec.image_url,
                predicted_class=rec.predicted_class,
                predicted_name_vi=name_vi,
                confidence=float(rec.confidence),
                is_confident=rec.is_confident,
                top_predictions=top_items,
                model_name=rec.model_name,
                inference_time_ms=float(rec.inference_time_ms),
                source_type=rec.source_type,
                created_at=rec.created_at,
            )
        )
    return results


@router.delete("/history/{history_id}", status_code=status.HTTP_200_OK)
def remove_history_item(history_id: int, db: Session = Depends(get_db)) -> dict[str, str]:
    """Xóa một mục trong lịch sử nhận diện."""
    deleted = delete_history_item(db, history_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy lịch sử ID={history_id}.",
        )
    return {"message": "Đã xóa bản ghi lịch sử."}


@router.get("/model-info")
def get_model_info(settings: Settings = Depends(get_settings)) -> dict:
    """Trả về thông tin mô hình tốt nhất và bảng so sánh mô hình (nếu có)."""
    config_path = Path(settings.model_dir) / "inference_config.json"
    comparison_path = PROJECT_ROOT / "artifacts" / "comparison" / "model_comparison.json"

    inference_config = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            inference_config = json.load(f)

    comparison = []
    if comparison_path.exists():
        with comparison_path.open("r", encoding="utf-8") as f:
            comparison = json.load(f)

    return {
        "inference_config": inference_config,
        "comparison": comparison,
    }
