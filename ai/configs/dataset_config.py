"""Cấu hình trung tâm cho bộ dữ liệu và 15 lớp rau phổ biến tại Việt Nam."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VegetableClassSpec:
    """Thông tin chuẩn hóa cho từng lớp rau."""

    class_key: str
    name_vi: str
    scientific_name: str
    group: str


# Đường dẫn gốc dự án (tự động xác định từ vị trí file này: ai/configs/dataset_config.py)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_OOD_DIR: Path = DATA_DIR / "ood_samples"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
EDA_ARTIFACTS_DIR: Path = ARTIFACTS_DIR / "eda"

# Danh sách 15 lớp rau cố định (single source of truth cho AI, Dataset và MySQL)
VEGETABLE_CLASSES: tuple[VegetableClassSpec, ...] = (
    VegetableClassSpec("rau_muong", "Rau muống", "Ipomoea aquatica", "Rau ăn lá"),
    VegetableClassSpec("rau_cai_xanh", "Rau cải xanh", "Brassica juncea", "Rau ăn lá"),
    VegetableClassSpec("rau_cai_ngot", "Rau cải ngọt", "Brassica rapa var. chinensis", "Rau ăn lá"),
    VegetableClassSpec("rau_ngot", "Rau ngót", "Sauropus androgynus", "Rau ăn lá"),
    VegetableClassSpec("rau_mong_toi", "Rau mồng tơi", "Basella alba", "Rau ăn lá"),
    VegetableClassSpec("rau_den", "Rau dền", "Amaranthus tricolor", "Rau ăn lá"),
    VegetableClassSpec("rau_xa_lach", "Rau xà lách", "Lactuca sativa", "Rau ăn lá / cuốn"),
    VegetableClassSpec("bap_cai", "Bắp cải", "Brassica oleracea var. capitata", "Rau thân cuộn"),
    VegetableClassSpec("sup_lo", "Súp lơ", "Brassica oleracea var. botrytis", "Rau bông"),
    VegetableClassSpec("rau_can", "Rau cần", "Oenanthe javanica / Apium graveolens", "Rau thân lá"),
    VegetableClassSpec("rau_day", "Rau đay", "Corchorus olitorius", "Rau ăn lá"),
    VegetableClassSpec("rau_diep_ca", "Rau diếp cá", "Houttuynia cordata", "Rau thơm / gia vị"),
    VegetableClassSpec("hanh_la", "Hành lá", "Allium fistulosum", "Rau gia vị"),
    VegetableClassSpec("rau_hung_que", "Rau húng quế", "Ocimum basilicum", "Rau thơm / gia vị"),
    VegetableClassSpec("rau_kinh_gioi", "Rau kinh giới", "Elsholtzia ciliata", "Rau thơm / gia vị"),
)

CLASS_KEYS: tuple[str, ...] = tuple(item.class_key for item in VEGETABLE_CLASSES)
CLASS_MAP: dict[str, VegetableClassSpec] = {item.class_key: item for item in VEGETABLE_CLASSES}

# Quy tắc kiểm tra ảnh đầu vào hợp lệ
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MIN_IMAGE_WIDTH: int = 64
MIN_IMAGE_HEIGHT: int = 64
MIN_FILE_SIZE_BYTES: int = 1024  # 1 KB — loại file rỗng hoặc hỏng
MAX_FILE_SIZE_BYTES: int = 20 * 1024 * 1024  # 20 MB

# Ngưỡng phát hiện ảnh trùng lặp / gần giống (chống Data Leakage)
DHASH_SIZE: int = 8  # tạo chữ ký 64-bit
NEAR_DUPLICATE_HAMMING_THRESHOLD: int = 4  # <= 4 bit khác biệt được gom cùng cụm

# Tỉ lệ chia tập dữ liệu (Train / Validation / Test)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
RANDOM_SEED: int = 42

# Kích thước chuẩn đầu vào cho các mô hình CNN / Transfer Learning
MODEL_INPUT_SIZE: tuple[int, int] = (224, 224)
