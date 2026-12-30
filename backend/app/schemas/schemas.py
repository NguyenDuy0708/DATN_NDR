"""Pydantic schemas cho dữ liệu vào/ra của REST API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class TopPredictionItem(BaseModel):
    """Một ứng viên dự đoán trong Top-K."""

    class_key: str
    name_vi: str
    confidence: float


class VegetableOut(BaseModel):
    """Thông tin chi tiết một loại rau từ MySQL."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    class_key: str
    name_vi: str
    scientific_name: str | None
    vegetable_group: str | None
    identifying_features: str
    nutrition_info: str
    common_uses: str


class PredictionResponse(BaseModel):
    """Kết quả trả về khi nhận diện ảnh rau."""

    status: str  # "recognized" hoặc "uncertain"
    is_confident: bool
    message: str
    predicted_class: str
    predicted_name_vi: str
    confidence: float
    confidence_threshold: float
    top_predictions: list[TopPredictionItem]
    vegetable: VegetableOut | None
    model_name: str
    inference_time_ms: float
    image_url: str
    history_id: int | None


class HistoryItemOut(BaseModel):
    """Một bản ghi lịch sử nhận diện."""

    id: int
    image_url: str
    predicted_class: str
    predicted_name_vi: str
    confidence: float
    is_confident: bool
    top_predictions: list[TopPredictionItem]
    model_name: str
    inference_time_ms: float
    source_type: str
    created_at: datetime


class HealthResponse(BaseModel):
    """Trạng thái hoạt động của hệ thống."""

    status: str
    model_loaded: bool
    model_name: str | None
    device: str | None
    num_classes: int
    confidence_threshold: float
    database_connected: bool
