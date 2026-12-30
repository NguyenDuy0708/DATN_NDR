-- Dữ liệu chuẩn cho 15 loại rau phổ biến tại Việt Nam
USE `datn_ndr`;

INSERT INTO `vegetables` (
  `class_key`, `name_vi`, `scientific_name`, `vegetable_group`,
  `identifying_features`, `nutrition_info`, `common_uses`
) VALUES
(
  'rau_muong', 'Rau muống', 'Ipomoea aquatica', 'Rau ăn lá',
  'Thân rỗng dạng ống màu xanh hoặc hơi tím, lá mọc so le hình mũi mác hoặc đầu mũi tên thuôn dài.',
  'Giàu chất xơ, vitamin A, vitamin C, sắt và folate hỗ trợ tiêu hóa và tạo máu.',
  'Thường dùng xào tỏi, luộc lấy nước dầm sấu/chanh, nấu canh chua hoặc ăn kèm bún riêu.'
),
(
  'rau_cai_xanh', 'Rau cải xanh', 'Brassica juncea', 'Rau ăn lá',
  'Lá xanh đậm bản to, bề mặt hơi nhăn, mép lá có răng cưa/khía rõ, vị hơi hăng nồng đặc trưng.',
  'Chứa nhiều vitamin K, vitamin C, beta-carotene và chất chống oxy hóa glucosinolate.',
  'Dùng nấu canh gừng thịt bằm, xào, nhúng lẩu, muối dưa cải hoặc ăn kèm bánh xèo.'
),
(
  'rau_cai_ngot', 'Rau cải ngọt', 'Brassica rapa var. chinensis', 'Rau ăn lá',
  'Lá xanh tươi, bề mặt trơn láng ít răng cưa hơn cải xanh, cuống lá tròn mọng nước, vị ngọt thanh.',
  'Giàu vitamin A, C, canxi, kali và chất xơ dễ tiêu hóa.',
  'Phổ biến trong món canh cải ngọt thịt bằm/tôm, cải ngọt luộc chấm xì dầu, xào tỏi hoặc nấu mì.'
),
(
  'rau_ngot', 'Rau ngót', 'Sauropus androgynus', 'Rau ăn lá',
  'Cành nhỏ vươn thẳng có nhiều lá hình bầu dục mỏng mọc đối xứng so le dọc hai bên cuống.',
  'Hàm lượng đạm thực vật cao, giàu vitamin A, C, canxi và phốt pho.',
  'Nấu canh rau ngót thịt nạc băm, nấu canh tôm khô hoặc cua đồng giải nhiệt.'
),
(
  'rau_mong_toi', 'Rau mồng tơi', 'Basella alba', 'Rau ăn lá',
  'Thân leo mập màu xanh hoặc tím, lá dày mọng hình tim tròn bóng mượt, khi vò có độ nhớt tự nhiên.',
  'Cung cấp chất nhầy pectin tốt cho đường ruột, giàu vitamin A, C, sắt và canxi.',
  'Nấu canh cua đồng với rau đay/mướp, nấu canh tôm hoặc luộc chấm mắm.'
),
(
  'rau_den', 'Rau dền', 'Amaranthus tricolor', 'Rau ăn lá',
  'Lá hình bầu dục đầu hơi nhọn, có loại dền đỏ (tím hồng), dền xanh hoặc dền khoang.',
  'Giàu sắt, canxi, vitamin C, magie và chất chống oxy hóa betalain (ở dền đỏ).',
  'Dùng nấu canh tôm khô, canh thịt bằm hoặc luộc chấm nước tương/mắm tỏi.'
),
(
  'rau_xa_lach', 'Rau xà lách', 'Lactuca sativa', 'Rau ăn lá / cuốn',
  'Lá mỏng mềm, màu xanh non hoặc xanh vàng, mép lá lượn sóng/xoăn, mọc xếp tán hoặc cuộn lỏng.',
  'Nhiều nước, ít calo, giàu vitamin K, vitamin A và folate.',
  'Chuyên dùng ăn sống, làm salad trộn, cuốn bánh tráng hoặc ăn kèm đồ nướng.'
),
(
  'bap_cai', 'Bắp cải', 'Brassica oleracea var. capitata', 'Rau thân cuộn',
  'Các lá to dày có gân trắng nổi rõ, cuộn chặt thành khối tròn hoặc hơi dẹt màu xanh nhạt hay tím.',
  'Giàu vitamin C, vitamin K, chất xơ và hợp chất sulforaphane có lợi cho dạ dày.',
  'Dùng luộc, xào cà chua, muối xổi, làm gỏi gà bắp cải hoặc cuộn thịt hấp.'
),
(
  'sup_lo', 'Súp lơ', 'Brassica oleracea var. botrytis', 'Rau bông',
  'Phần ăn là cụm hoa dày đặc xếp khít màu trắng (súp lơ trắng) hoặc xanh (bông cải xanh), bao quanh bởi lá dày.',
  'Giàu vitamin C, K, B6, kali và chất chống oxy hóa tốt cho tim mạch.',
  'Dùng xào thịt bò, luộc, hấp, nấu súp hoặc nướng.'
),
(
  'rau_can', 'Rau cần', 'Oenanthe javanica / Apium graveolens', 'Rau thân lá',
  'Cần ta có thân đốt dài rỗng và lá xẻ thùy; cần tây có bẹ thân to giòn và lá răng cưa thơm nồng.',
  'Giàu kali, vitamin K, folate và tinh dầu tự nhiên hỗ trợ điều hòa huyết áp.',
  'Thường xào thịt bò, xào mực, nhúng lẩu cá hoặc ép nước (cần tây).'
),
(
  'rau_day', 'Rau đay', 'Corchorus olitorius', 'Rau ăn lá',
  'Lá thuôn dài nhọn đầu, mép có răng cưa mịn, thân mảnh màu xanh hoặc hơi đỏ, tạo độ nhớt khi nấu.',
  'Chứa nhiều chất xơ hòa tan, canxi, sắt và vitamin E.',
  'Món đặc trưng là canh cua rau đay mồng tơi, canh cá hoặc canh tôm.'
),
(
  'rau_diep_ca', 'Rau diếp cá', 'Houttuynia cordata', 'Rau thơm / gia vị',
  'Lá hình tim đầu nhọn, mặt trên xanh sẫm, mặt dưới và cuống thường hơi tía, mùi tanh nhẹ đặc trưng.',
  'Chứa flavonoid, quercetin và tinh dầu có tính kháng khuẩn, thanh nhiệt.',
  'Chủ yếu ăn sống kèm các món bún/bánh xèo hoặc xay nước uống giải nhiệt.'
),
(
  'hanh_la', 'Hành lá', 'Allium fistulosum', 'Rau gia vị',
  'Lá dạng ống rỗng dài màu xanh tươi, phần gốc thân màu trắng có rễ chùm nhỏ, mùi thơm hăng.',
  'Cung cấp vitamin K, vitamin C, allicin và hợp chất lưu huỳnh kháng viêm.',
  'Dùng nêm canh, làm mỡ hành, phi thơm món xào, cháo hoặc bánh cuốn.'
),
(
  'rau_hung_que', 'Rau húng quế', 'Ocimum basilicum', 'Rau thơm / gia vị',
  'Lá hình bầu dục thuôn nhọn, bề mặt trơn bóng màu xanh đậm, thân và ngọn hoa thường ánh tím, mùi thơm dịu.',
  'Giàu vitamin K, mangan và tinh dầu eugenol/linalool chống oxy hóa.',
  'Ăn sống kèm phở, bún bò, gỏi cuốn hoặc xào với nghêu/ốc/thịt gà.'
),
(
  'rau_kinh_gioi', 'Rau kinh giới', 'Elsholtzia ciliata', 'Rau thơm / gia vị',
  'Lá mọc đối có mép răng cưa rõ, bề mặt hơi nhám có lông mịn (không bóng như húng quế), mặt dưới nhạt hơn.',
  'Chứa tinh dầu thymol, carvacrol và vitamin C hỗ trợ giải cảm, tiêu hóa.',
  'Ăn sống kèm bún đậu mắm tôm, bún riêu, nem nướng hoặc dùng trong bài thuốc dân gian.'
)
ON DUPLICATE KEY UPDATE
  `name_vi` = VALUES(`name_vi`),
  `scientific_name` = VALUES(`scientific_name`),
  `vegetable_group` = VALUES(`vegetable_group`),
  `identifying_features` = VALUES(`identifying_features`),
  `nutrition_info` = VALUES(`nutrition_info`),
  `common_uses` = VALUES(`common_uses`);
