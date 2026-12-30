"""Dịch vụ lưu lịch sử nhận diện và truy vấn thông tin rau từ MySQL."""

from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.db.models import PredictionHistory, Vegetable


def get_vegetable_by_key(db: Session, class_key: str) -> Vegetable | None:
    """Tìm thông tin loại rau theo class_key."""
    return db.query(Vegetable).filter(Vegetable.class_key == class_key).first()


def list_all_vegetables(db: Session) -> list[Vegetable]:
    """Lấy toàn bộ danh sách các loại rau trong cơ sở dữ liệu."""
    return db.query(Vegetable).order_by(Vegetable.id.asc()).all()


def create_prediction_history(
    db: Session,
    *,
    image_filename: str,
    image_url: str,
    prediction: dict,
    vegetable: Vegetable | None,
    source_type: str,
) -> PredictionHistory:
    """Lưu một bản ghi kết quả nhận diện mới vào bảng prediction_history."""
    record = PredictionHistory(
        image_filename=image_filename,
        image_url=image_url,
        predicted_class=prediction["predicted_class"],
        vegetable_id=vegetable.id if vegetable is not None else None,
        confidence=prediction["confidence"],
        is_confident=prediction["is_confident"],
        top_predictions_json=prediction["top_predictions"],
        model_name=prediction["model_name"],
        inference_time_ms=prediction["inference_time_ms"],
        source_type=source_type,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_recent_history(db: Session, limit: int = 20) -> list[PredictionHistory]:
    """Lấy danh sách lịch sử nhận diện gần đây nhất."""
    return (
        db.query(PredictionHistory)
        .order_by(desc(PredictionHistory.created_at), desc(PredictionHistory.id))
        .limit(limit)
        .all()
    )


def delete_history_item(db: Session, history_id: int) -> bool:
    """Xóa một bản ghi lịch sử theo ID."""
    record = db.query(PredictionHistory).filter(PredictionHistory.id == history_id).first()
    if record is None:
        return False
    db.delete(record)
    db.commit()
    return True
