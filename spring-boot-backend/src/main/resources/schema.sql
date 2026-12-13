CREATE TABLE IF NOT EXISTS patients (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    patient_id VARCHAR(64) NOT NULL UNIQUE COMMENT '患者编号',
    name VARCHAR(64) NOT NULL COMMENT '患者姓名',
    gender TINYINT COMMENT '性别（0女，1男）',
    age INT COMMENT '年龄',
    phone VARCHAR(20) COMMENT '联系电话',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    INDEX idx_patient_id (patient_id),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='患者信息表';

CREATE TABLE IF NOT EXISTS diagnosis_records (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    record_id VARCHAR(64) NOT NULL UNIQUE COMMENT '记录编号',
    patient_id BIGINT COMMENT '关联患者ID',
    image_path VARCHAR(512) NOT NULL COMMENT 'MinIO存储路径',
    image_hash VARCHAR(64) COMMENT '图片内容哈希',
    results_json TEXT COMMENT '8类概率结果JSON',
    positive_count INT DEFAULT 0 COMMENT '阳性检出数量',
    status TINYINT DEFAULT 0 COMMENT '状态（0待诊断，1已完成）',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_record_id (record_id),
    INDEX idx_patient_id (patient_id),
    INDEX idx_image_hash (image_hash),
    INDEX idx_status (status),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='诊断记录表';

CREATE TABLE IF NOT EXISTS users (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(64) NOT NULL UNIQUE COMMENT '用户名',
    password VARCHAR(256) NOT NULL COMMENT '加密后的密码',
    role VARCHAR(32) DEFAULT 'DOCTOR' COMMENT '角色（ADMIN/DOCTOR）',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='用户表';

INSERT IGNORE INTO users (username, password, role) VALUES 
('admin', '$2a$10$yuW0zjod1GJrDxbUMJzrDe0/kl.b2rZ5zYJwavtcZXlhcxYMLZYK6', 'ADMIN'),
('doctor', '$2a$10$yuW0zjod1GJrDxbUMJzrDe0/kl.b2rZ5zYJwavtcZXlhcxYMLZYK6', 'DOCTOR');
