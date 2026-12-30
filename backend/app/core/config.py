"""Cấu hình trung tâm cho Backend FastAPI và kết nối MySQL."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
BACKEND_DIR: Path = PROJECT_ROOT / "backend"
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"


class Settings(BaseSettings):
    """Đọc cấu hình từ biến môi trường hoặc file backend/.env."""

    app_name: str = "Hệ thống Nhận diện Rau Việt Nam (DATN_NDR)"
    app_version: str = "1.0.0"

    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str = ""
    db_name: str = "datn_ndr"

    model_dir: Path = PROJECT_ROOT / "artifacts" / "best_model"
    upload_dir: Path = BACKEND_DIR / "uploads"
    max_upload_mb: int = 10

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def database_url(self) -> str:
        """Tạo chuỗi kết nối SQLAlchemy tới MySQL (PyMySQL)."""
        user = quote_plus(self.db_user)
        password = quote_plus(self.db_password)
        auth = f"{user}:{password}" if password else user
        return f"mysql+pymysql://{auth}@{self.db_host}:{self.db_port}/{self.db_name}?charset=utf8mb4"

    @property
    def server_base_url(self) -> str:
        return f"mysql+pymysql://{quote_plus(self.db_user)}:{quote_plus(self.db_password)}@{self.db_host}:{self.db_port}/?charset=utf8mb4"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Trả về instance Settings dùng chung (cached)."""
    return Settings()
