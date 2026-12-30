-- Schema cơ sở dữ liệu MySQL cho hệ thống nhận diện rau Việt Nam (DATN_NDR)
CREATE DATABASE IF NOT EXISTS `datn_ndr`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `datn_ndr`;

CREATE TABLE IF NOT EXISTS `vegetables` (
  `id` INT AUTO_INCREMENT PRIMARY KEY,
  `class_key` VARCHAR(64) NOT NULL UNIQUE COMMENT 'Khóa ánh xạ với nhãn đầu ra của mô hình AI',
  `name_vi` VARCHAR(120) NOT NULL COMMENT 'Tên tiếng Việt',
  `scientific_name` VARCHAR(160) NULL COMMENT 'Tên khoa học',
  `vegetable_group` VARCHAR(80) NULL COMMENT 'Nhóm rau',
  `identifying_features` TEXT NOT NULL COMMENT 'Đặc điểm hình thái giúp phân biệt',
  `nutrition_info` TEXT NOT NULL COMMENT 'Giá trị dinh dưỡng chính',
  `common_uses` TEXT NOT NULL COMMENT 'Cách chế biến / công dụng phổ biến',
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `prediction_history` (
  `id` INT AUTO_INCREMENT PRIMARY KEY,
  `image_filename` VARCHAR(255) NOT NULL COMMENT 'Tên file ảnh lưu trong backend/uploads',
  `image_url` VARCHAR(255) NOT NULL COMMENT 'Đường dẫn URL tương đối để hiển thị ảnh',
  `predicted_class` VARCHAR(64) NOT NULL COMMENT 'class_key dự đoán hoặc unknown nếu dưới ngưỡng',
  `vegetable_id` INT NULL COMMENT 'Khóa ngoại tới bảng vegetables (NULL nếu uncertain)',
  `confidence` DECIMAL(5,4) NOT NULL COMMENT 'Độ tin cậy Top-1 (0.0000 - 1.0000)',
  `is_confident` TINYINT(1) NOT NULL DEFAULT 1 COMMENT '1: đạt ngưỡng tin cậy, 0: không chắc chắn',
  `top_predictions_json` JSON NOT NULL COMMENT 'Danh sách Top-3 dự đoán kèm xác suất',
  `model_name` VARCHAR(64) NOT NULL COMMENT 'Tên mô hình thực hiện suy luận',
  `inference_time_ms` DECIMAL(8,2) NOT NULL COMMENT 'Thời gian suy luận (ms)',
  `source_type` VARCHAR(20) NOT NULL DEFAULT 'upload' COMMENT 'upload hoặc camera',
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT `fk_history_vegetable`
    FOREIGN KEY (`vegetable_id`) REFERENCES `vegetables` (`id`)
    ON DELETE SET NULL ON UPDATE CASCADE,
  INDEX `idx_history_created_at` (`created_at` DESC),
  INDEX `idx_history_predicted_class` (`predicted_class`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
