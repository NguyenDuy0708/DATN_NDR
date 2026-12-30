"""Script khởi tạo database MySQL, tạo bảng và nạp dữ liệu 15 loại rau."""

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.core.database import Base, SessionLocal, engine
from backend.app.db.models import Vegetable

VEGETABLE_SEED_DATA: tuple[dict[str, str], ...] = (
    {
        "class_key": "rau_muong",
        "name_vi": "Rau muống",
        "scientific_name": "Ipomoea aquatica",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Thân rỗng dạng ống màu xanh hoặc hơi tím, lá mọc so le hình mũi mác hoặc đầu mũi tên thuôn dài.",
        "nutrition_info": "Giàu chất xơ, vitamin A, vitamin C, sắt và folate hỗ trợ tiêu hóa và tạo máu.",
        "common_uses": "Thường dùng xào tỏi, luộc lấy nước dầm sấu/chanh, nấu canh chua hoặc ăn kèm bún riêu.",
    },
    {
        "class_key": "rau_cai_xanh",
        "name_vi": "Rau cải xanh",
        "scientific_name": "Brassica juncea",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Lá xanh đậm bản to, bề mặt hơi nhăn, mép lá có răng cưa/khía rõ, vị hơi hăng nồng đặc trưng.",
        "nutrition_info": "Chứa nhiều vitamin K, vitamin C, beta-carotene và chất chống oxy hóa glucosinolate.",
        "common_uses": "Dùng nấu canh gừng thịt bằm, xào, nhúng lẩu, muối dưa cải hoặc ăn kèm bánh xèo.",
    },
    {
        "class_key": "rau_cai_ngot",
        "name_vi": "Rau cải ngọt",
        "scientific_name": "Brassica rapa var. chinensis",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Lá xanh tươi, bề mặt trơn láng ít răng cưa hơn cải xanh, cuống lá tròn mọng nước, vị ngọt thanh.",
        "nutrition_info": "Giàu vitamin A, C, canxi, kali và chất xơ dễ tiêu hóa.",
        "common_uses": "Phổ biến trong món canh cải ngọt thịt bằm/tôm, cải ngọt luộc chấm xì dầu, xào tỏi hoặc nấu mì.",
    },
    {
        "class_key": "rau_ngot",
        "name_vi": "Rau ngót",
        "scientific_name": "Sauropus androgynus",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Cành nhỏ vươn thẳng có nhiều lá hình bầu dục mỏng mọc đối xứng so le dọc hai bên cuống.",
        "nutrition_info": "Hàm lượng đạm thực vật cao, giàu vitamin A, C, canxi và phốt pho.",
        "common_uses": "Nấu canh rau ngót thịt nạc băm, nấu canh tôm khô hoặc cua đồng giải nhiệt.",
    },
    {
        "class_key": "rau_mong_toi",
        "name_vi": "Rau mồng tơi",
        "scientific_name": "Basella alba",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Thân leo mập màu xanh hoặc tím, lá dày mọng hình tim tròn bóng mượt, khi vò có độ nhớt tự nhiên.",
        "nutrition_info": "Cung cấp chất nhầy pectin tốt cho đường ruột, giàu vitamin A, C, sắt và canxi.",
        "common_uses": "Nấu canh cua đồng với rau đay/mướp, nấu canh tôm hoặc luộc chấm mắm.",
    },
    {
        "class_key": "rau_den",
        "name_vi": "Rau dền",
        "scientific_name": "Amaranthus tricolor",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Lá hình bầu dục đầu hơi nhọn, có loại dền đỏ (tím hồng), dền xanh hoặc dền khoang.",
        "nutrition_info": "Giàu sắt, canxi, vitamin C, magie và chất chống oxy hóa betalain (ở dền đỏ).",
        "common_uses": "Dùng nấu canh tôm khô, canh thịt bằm hoặc luộc chấm nước tương/mắm tỏi.",
    },
    {
        "class_key": "rau_xa_lach",
        "name_vi": "Rau xà lách",
        "scientific_name": "Lactuca sativa",
        "vegetable_group": "Rau ăn lá / cuốn",
        "identifying_features": "Lá mỏng mềm, màu xanh non hoặc xanh vàng, mép lá lượn sóng/xoăn, mọc xếp tán hoặc cuộn lỏng.",
        "nutrition_info": "Nhiều nước, ít calo, giàu vitamin K, vitamin A và folate.",
        "common_uses": "Chuyên dùng ăn sống, làm salad trộn, cuốn bánh tráng hoặc ăn kèm đồ nướng.",
    },
    {
        "class_key": "bap_cai",
        "name_vi": "Bắp cải",
        "scientific_name": "Brassica oleracea var. capitata",
        "vegetable_group": "Rau thân cuộn",
        "identifying_features": "Các lá to dày có gân trắng nổi rõ, cuộn chặt thành khối tròn hoặc hơi dẹt màu xanh nhạt hay tím.",
        "nutrition_info": "Giàu vitamin C, vitamin K, chất xơ và hợp chất sulforaphane có lợi cho dạ dày.",
        "common_uses": "Dùng luộc, xào cà chua, muối xổi, làm gỏi gà bắp cải hoặc cuộn thịt hấp.",
    },
    {
        "class_key": "sup_lo",
        "name_vi": "Súp lơ",
        "scientific_name": "Brassica oleracea var. botrytis",
        "vegetable_group": "Rau bông",
        "identifying_features": "Phần ăn là cụm hoa dày đặc xếp khít màu trắng (súp lơ trắng) hoặc xanh (bông cải xanh), bao quanh bởi lá dày.",
        "nutrition_info": "Giàu vitamin C, K, B6, kali và chất chống oxy hóa tốt cho tim mạch.",
        "common_uses": "Dùng xào thịt bò, luộc, hấp, nấu súp hoặc nướng.",
    },
    {
        "class_key": "rau_can",
        "name_vi": "Rau cần",
        "scientific_name": "Oenanthe javanica / Apium graveolens",
        "vegetable_group": "Rau thân lá",
        "identifying_features": "Cần ta có thân đốt dài rỗng và lá xẻ thùy; cần tây có bẹ thân to giòn và lá răng cưa thơm nồng.",
        "nutrition_info": "Giàu kali, vitamin K, folate và tinh dầu tự nhiên hỗ trợ điều hòa huyết áp.",
        "common_uses": "Thường xào thịt bò, xào mực, nhúng lẩu cá hoặc ép nước (cần tây).",
    },
    {
        "class_key": "rau_day",
        "name_vi": "Rau đay",
        "scientific_name": "Corchorus olitorius",
        "vegetable_group": "Rau ăn lá",
        "identifying_features": "Lá thuôn dài nhọn đầu, mép có răng cưa mịn, thân mảnh màu xanh hoặc hơi đỏ, tạo độ nhớt khi nấu.",
        "nutrition_info": "Chứa nhiều chất xơ hòa tan, canxi, sắt và vitamin E.",
        "common_uses": "Món đặc trưng là canh cua rau đay mồng tơi, canh cá hoặc canh tôm.",
    },
    {
        "class_key": "rau_diep_ca",
        "name_vi": "Rau diếp cá",
        "scientific_name": "Houttuynia cordata",
        "vegetable_group": "Rau thơm / gia vị",
        "identifying_features": "Lá hình tim đầu nhọn, mặt trên xanh sẫm, mặt dưới và cuống thường hơi tía, mùi tanh nhẹ đặc trưng.",
        "nutrition_info": "Chứa flavonoid, quercetin và tinh dầu có tính kháng khuẩn, thanh nhiệt.",
        "common_uses": "Chủ yếu ăn sống kèm các món bún/bánh xèo hoặc xay nước uống giải nhiệt.",
    },
    {
        "class_key": "hanh_la",
        "name_vi": "Hành lá",
        "scientific_name": "Allium fistulosum",
        "vegetable_group": "Rau gia vị",
        "identifying_features": "Lá dạng ống rỗng dài màu xanh tươi, phần gốc thân màu trắng có rễ chùm nhỏ, mùi thơm hăng.",
        "nutrition_info": "Cung cấp vitamin K, vitamin C, allicin và hợp chất lưu huỳnh kháng viêm.",
        "common_uses": "Dùng nêm canh, làm mỡ hành, phi thơm món xào, cháo hoặc bánh cuốn.",
    },
    {
        "class_key": "rau_hung_que",
        "name_vi": "Rau húng quế",
        "scientific_name": "Ocimum basilicum",
        "vegetable_group": "Rau thơm / gia vị",
        "identifying_features": "Lá hình bầu dục thuôn nhọn, bề mặt trơn bóng màu xanh đậm, thân và ngọn hoa thường ánh tím, mùi thơm dịu.",
        "nutrition_info": "Giàu vitamin K, mangan và tinh dầu eugenol/linalool chống oxy hóa.",
        "common_uses": "Ăn sống kèm phở, bún bò, gỏi cuốn hoặc xào với nghêu/ốc/thịt gà.",
    },
    {
        "class_key": "rau_kinh_gioi",
        "name_vi": "Rau kinh giới",
        "scientific_name": "Elsholtzia ciliata",
        "vegetable_group": "Rau thơm / gia vị",
        "identifying_features": "Lá mọc đối có mép răng cưa rõ, bề mặt hơi nhám có lông mịn (không bóng như húng quế), mặt dưới nhạt hơn.",
        "nutrition_info": "Chứa tinh dầu thymol, carvacrol và vitamin C hỗ trợ giải cảm, tiêu hóa.",
        "common_uses": "Ăn sống kèm bún đậu mắm tôm, bún riêu, nem nướng hoặc dùng trong bài thuốc dân gian.",
    },
)


def ensure_database_exists() -> None:
    """Tạo database datn_ndr trên MySQL nếu chưa tồn tại."""
    settings = get_settings()
    server_engine = create_engine(settings.server_base_url, pool_pre_ping=True)
    try:
        with server_engine.connect() as conn:
            conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{settings.db_name}` "
                    "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                )
            )
            conn.commit()
    finally:
        server_engine.dispose()


def seed_vegetables(db: Session) -> int:
    """Thêm mới hoặc cập nhật thông tin 15 loại rau vào bảng vegetables."""
    affected = 0
    for item in VEGETABLE_SEED_DATA:
        existing = db.query(Vegetable).filter(Vegetable.class_key == item["class_key"]).first()
        if existing is None:
            db.add(Vegetable(**item))
        else:
            existing.name_vi = item["name_vi"]
            existing.scientific_name = item["scientific_name"]
            existing.vegetable_group = item["vegetable_group"]
            existing.identifying_features = item["identifying_features"]
            existing.nutrition_info = item["nutrition_info"]
            existing.common_uses = item["common_uses"]
        affected += 1
    db.commit()
    return affected


def init_database() -> int:
    """Khởi tạo DB, tạo bảng và seed dữ liệu chuẩn."""
    ensure_database_exists()
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        return seed_vegetables(db)


if __name__ == "__main__":
    count = init_database()
    print(f"Đã khởi tạo MySQL database '{get_settings().db_name}' và đồng bộ {count} loại rau.")
