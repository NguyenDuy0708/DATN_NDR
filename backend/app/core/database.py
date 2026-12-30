"""Quản lý kết nối SQLAlchemy tới MySQL."""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.app.core.config import get_settings


class Base(DeclarativeBase):
    """Base class cho tất cả ORM models."""


settings = get_settings()
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=False,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    """Dependency cung cấp phiên làm việc MySQL cho mỗi request FastAPI."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
