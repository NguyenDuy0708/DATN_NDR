"""Định nghĩa các bảng MySQL bằng SQLAlchemy ORM."""

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, Numeric, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base


class Vegetable(Base):
    """Bảng danh mục và thông tin 15 loại rau phổ biến tại Việt Nam."""

    __tablename__ = "vegetables"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    class_key: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name_vi: Mapped[str] = mapped_column(String(120), nullable=False)
    scientific_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    vegetable_group: Mapped[str | None] = mapped_column(String(80), nullable=True)
    identifying_features: Mapped[str] = mapped_column(Text, nullable=False)
    nutrition_info: Mapped[str] = mapped_column(Text, nullable=False)
    common_uses: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.current_timestamp(), nullable=False
    )

    predictions: Mapped[list["PredictionHistory"]] = relationship(back_populates="vegetable")


class PredictionHistory(Base):
    """Bảng lưu lịch sử nhận diện hình ảnh rau."""

    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_url: Mapped[str] = mapped_column(String(255), nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    vegetable_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("vegetables.id", ondelete="SET NULL", onupdate="CASCADE"), nullable=True
    )
    confidence: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    is_confident: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    top_predictions_json: Mapped[list] = mapped_column(JSON, nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    inference_time_ms: Mapped[float] = mapped_column(Numeric(8, 2), nullable=False)
    source_type: Mapped[str] = mapped_column(String(20), default="upload", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.current_timestamp(), nullable=False, index=True
    )

    vegetable: Mapped[Vegetable | None] = relationship(back_populates="predictions")
