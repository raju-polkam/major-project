"""
Configuration for Accident Detection System
Copy this file to config.py and update with your actual credentials
"""

# ============== EMAIL CONFIGURATION ==============
EMAIL_CONFIG = {
    # Your Gmail account (sender)
    'sender_email': 'your_email@gmail.com',

    # Gmail App Password (NOT your regular password)
    # Generate at: https://myaccount.google.com/apppasswords
    'sender_password': 'xxxx xxxx xxxx xxxx',

    # Admin email (receives accident alerts)
    'admin_email': 'admin@example.com',

    # SMTP Server settings (Gmail)
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 587
}

# ============== DATABASE CONFIGURATION ==============
DB_CONFIG = {
    'host': 'localhost',        # Database host
    'user': 'root',             # MySQL username
    'password': 'Password123@', # MySQL password
    'database': 'accident_detection_db'  # Database name
}

# ============== APPLICATION SETTINGS ==============
APP_CONFIG = {
    'SECRET_KEY': 'change_this_to_random_secret_key',  # Flask secret key
    'UPLOAD_FOLDER': 'static/uploads',                  # Upload directory
    'MAX_CONTENT_LENGTH': 100 * 1024 * 1024,           # Max file size (100MB for videos)
    'ALLOWED_EXTENSIONS': {'png', 'jpg', 'jpeg', 'gif', 'mp4', 'avi', 'mov', 'mkv'}  # Allowed file types including videos
}

# ============== MODEL PATHS ==============
MODEL_PATHS = {
    'yolov8': 'yolov8n.pt',                    # YOLOv8 model (auto-downloads)
    'yolov9': 'models/yolov9_accident.pt',     # YOLOv9 custom model
    'yolov11': 'models/yolov11_accident.pt'    # YOLOv11 custom model
}

# ============== DETECTION SETTINGS ==============
DETECTION_CONFIG = {
    'confidence_threshold': 0.5,   # Minimum confidence (0.0 to 1.0)
    'default_model': 'yolov8',     # Default YOLO model to use
    'save_annotated': True         # Save images with bounding boxes
}

# ============== ALERT SETTINGS ==============
ALERT_CONFIG = {
    'send_email_alerts': False,    # Disable email alerts for testing
    'alert_cooldown': 60,          # Seconds between duplicate alerts
    'log_detections': True         # Save detection logs to database
}

# ============== INSTRUCTIONS ==============
"""
SETUP INSTRUCTIONS:

1. EMAIL SETUP:
   - Go to https://myaccount.google.com/security
   - Enable 2-Step Verification
   - Generate App Password for "Mail"
   - Copy password to 'sender_password' above

2. DATABASE SETUP:
   - Install XAMPP or MySQL
   - Start MySQL service
   - Database will be created automatically

3. MODELS:
   - YOLOv8 downloads automatically
   - Place custom models in 'models/' folder
   - Update MODEL_PATHS if using different names

4. SAVE CONFIG:
   - This file is already config.py
   - Import in app.py: from config import *
   - Never commit config.py to git (add to .gitignore)

5. SECURITY:
   - Change SECRET_KEY to random string
   - Keep passwords secure
   - Don't share config.py file
"""
