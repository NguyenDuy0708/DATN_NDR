"""Entry point ứng dụng FastAPI phục vụ API nhận diện và giao diện Web."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router as api_router
from backend.app.core.config import FRONTEND_DIR, get_settings
from backend.app.db.init_db import init_database
from backend.app.services.model_service import ModelInferenceService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Khởi tạo thư mục upload, nạp mô hình AI và kiểm tra DB khi khởi động server."""
    settings = get_settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    model_service = ModelInferenceService(settings)
    try:
        model_service.load()
        print(
            f"[Startup] Đã nạp mô hình '{model_service.model_name}' "
            f"trên '{model_service.device}' ({len(model_service.class_names)} lớp)."
        )
    except FileNotFoundError as exc:
        print(f"[Startup Warning] {exc}")

    app.state.model_service = model_service

    try:
        seeded = init_database()
        print(f"[Startup] Đã kết nối MySQL '{settings.db_name}' (đồng bộ {seeded} loại rau).")
    except Exception as exc:
        print(f"[Startup Warning] Chưa kết nối được MySQL khi khởi động: {exc}")

    yield


def create_app() -> FastAPI:
    """Tạo và cấu hình ứng dụng FastAPI."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="REST API nhận diện các loại rau phổ biến tại Việt Nam bằng Deep Learning (PyTorch).",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/uploads", StaticFiles(directory=str(settings.upload_dir)), name="uploads")

    if FRONTEND_DIR.exists() and (FRONTEND_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
