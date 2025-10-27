-- ============================================
-- Accident Detection System Database Setup
-- ============================================

-- Create database
CREATE DATABASE IF NOT EXISTS accident_detection_db;
USE accident_detection_db;

-- ============================================
-- Users Table
-- ============================================
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(100) UNIQUE NOT NULL,
    email VARCHAR(100) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    is_active BOOLEAN DEFAULT TRUE,
    
    INDEX idx_username (username),
    INDEX idx_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ============================================
-- Detections Table
-- ============================================
CREATE TABLE IF NOT EXISTS detections (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    image_path VARCHAR(255) NOT NULL,
    detection_result VARCHAR(50) NOT NULL,
    confidence FLOAT DEFAULT 0.0,
    model_used VARCHAR(20) DEFAULT 'yolov8',
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    alert_sent BOOLEAN DEFAULT FALSE,
    
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_user_id (user_id),
    INDEX idx_detection_result (detection_result),
    INDEX idx_detected_at (detected_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ============================================
-- Alert Logs Table (Optional)
-- ============================================
CREATE TABLE IF NOT EXISTS alert_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    detection_id INT NOT NULL,
    alert_type VARCHAR(50) DEFAULT 'email',
    recipient VARCHAR(255) NOT NULL,
    sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status VARCHAR(20) DEFAULT 'sent',
    error_message TEXT,
    
    FOREIGN KEY (detection_id) REFERENCES detections(id) ON DELETE CASCADE,
    INDEX idx_detection_id (detection_id),
    INDEX idx_sent_at (sent_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ============================================
-- System Logs Table (Optional)
-- ============================================
CREATE TABLE IF NOT EXISTS system_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    log_level VARCHAR(20) DEFAULT 'INFO',
    log_message TEXT NOT NULL,
    log_source VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    INDEX idx_log_level (log_level),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ============================================
-- Sample Data (Optional - for testing)
-- ============================================

-- Insert sample admin user (password: admin123)
-- Password hash generated using werkzeug.security.generate_password_hash
-- INSERT INTO users (username, email, password) VALUES 
-- ('admin', 'admin@example.com', 'pbkdf2:sha256:260000$...');

-- ============================================
-- Useful Queries
-- ============================================

-- View all users
-- SELECT * FROM users;

-- View recent detections
-- SELECT d.*, u.username 
-- FROM detections d 
-- JOIN users u ON d.user_id = u.id 
-- ORDER BY d.detected_at DESC 
-- LIMIT 20;

-- Count detections by result
-- SELECT detection_result, COUNT(*) as count 
-- FROM detections 
-- GROUP BY detection_result;

-- Detection statistics by user
-- SELECT u.username, 
--        COUNT(*) as total_detections,
--        SUM(CASE WHEN d.detection_result = 'Accident Detected' THEN 1 ELSE 0 END) as accidents,
--        AVG(d.confidence) as avg_confidence
-- FROM users u
-- LEFT JOIN detections d ON u.id = d.user_id
-- GROUP BY u.id;

-- ============================================
-- Maintenance Queries
-- ============================================

-- Delete old detections (older than 90 days)
-- DELETE FROM detections WHERE detected_at < DATE_SUB(NOW(), INTERVAL 90 DAY);

-- Reset all data (CAUTION!)
-- TRUNCATE TABLE alert_logs;
-- TRUNCATE TABLE detections;
-- TRUNCATE TABLE users;

-- Drop and recreate database (CAUTION!)
-- DROP DATABASE IF EXISTS accident_detection_db;
-- CREATE DATABASE accident_detection_db;

-- ============================================
-- Backup Commands (Run in terminal)
-- ============================================

-- Backup database:
-- mysqldump -u root -p accident_detection_db > backup.sql

-- Restore database:
-- mysql -u root -p accident_detection_db < backup.sql

-- ============================================
-- Performance Optimization
-- ============================================

-- Add indexes for better query performance
-- Already included in table creation above

-- Analyze tables for optimization
-- ANALYZE TABLE users, detections, alert_logs;

-- Check table status
-- SHOW TABLE STATUS FROM accident_detection_db;

-- ============================================
-- Security Settings
-- ============================================

-- Create dedicated database user (recommended)
-- CREATE USER 'accident_user'@'localhost' IDENTIFIED BY 'secure_password';
-- GRANT ALL PRIVILEGES ON accident_detection_db.* TO 'accident_user'@'localhost';
-- FLUSH PRIVILEGES;

-- ============================================
-- End of Database Setup Script
-- ============================================