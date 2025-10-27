"""
Accident Detection and Alert System
Flask Backend Application
Author: Anuj Deshmukh
Uses: YOLOv8, YOLOv9, YOLOv11 for accident detection
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import torch
import numpy as np
from ultralytics import YOLO
import cv2
from datetime import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from config import *

app = Flask(__name__)
app.secret_key = APP_CONFIG['SECRET_KEY']

# Configuration
UPLOAD_FOLDER = APP_CONFIG['UPLOAD_FOLDER']
ALLOWED_EXTENSIONS = APP_CONFIG['ALLOWED_EXTENSIONS']
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = APP_CONFIG['MAX_CONTENT_LENGTH']

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs('models', exist_ok=True)

# ============== DATABASE FUNCTIONS ==============

def get_db_connection():
    """Create database connection"""
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except mysql.connector.Error as err:
        print(f"Error: {err}")
        return None

def init_database():
    """Initialize database and create tables"""
    try:
        # First connect without database to create it
        conn = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password']
        )
        cursor = conn.cursor()

        # Create database if not exists
        cursor.execute("CREATE DATABASE IF NOT EXISTS accident_detection_db")
        cursor.execute("USE accident_detection_db")

        # Create users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(100) UNIQUE NOT NULL,
                email VARCHAR(100) UNIQUE NOT NULL,
                password VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create detections table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT,
                image_path VARCHAR(255),
                detection_result VARCHAR(50),
                confidence FLOAT,
                model_used VARCHAR(20),
                detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        conn.commit()
        cursor.close()
        conn.close()
        print("Database initialized successfully!")
    except mysql.connector.Error as err:
        print(f"Database initialization error: {err}")
        print("Please ensure MySQL is running and credentials are correct.")

# ============== YOLO MODELS ==============

class AccidentDetector:
    def __init__(self):
        self.models = {}
        self.load_models()
    
    def load_models(self):
        """Load all YOLO models"""
        try:
            # Load YOLOv8
            print("Loading YOLOv8 model...")
            self.models['yolov8'] = YOLO('yolov8n.pt')  # or your trained model path
            print("✓ YOLOv8 loaded")

            # Load YOLOv9 (standard pre-trained model)
            try:
                print("Loading YOLOv9 model...")
                self.models['yolov9'] = YOLO('yolov9c.pt')  # Use standard YOLOv9 model
                print("✓ YOLOv9 loaded")
            except Exception as e:
                print(f"⚠ YOLOv9 model failed to load ({e}), using YOLOv8 as fallback")
                self.models['yolov9'] = self.models['yolov8']

            # Load YOLOv11 (standard pre-trained model)
            try:
                print("Loading YOLOv11 model...")
                self.models['yolov11'] = YOLO('yolo11n.pt')  # Use standard YOLOv11 model
                print("✓ YOLOv11 loaded")
            except Exception as e:
                print(f"⚠ YOLOv11 model failed to load ({e}), using YOLOv8 as fallback")
                self.models['yolov11'] = self.models['yolov8']

        except Exception as e:
            print(f"Error loading models: {e}")
    
    def detect_accident(self, image_path, model_name='yolov8'):
        """Detect accident in image using specified YOLO model"""
        try:
            # Select model
            model = self.models.get(model_name, self.models['yolov8'])

            # Read image
            img = cv2.imread(image_path)
            height, width = img.shape[:2]

            # Run detection
            results = model(img, conf=0.3, verbose=False)  # Lower confidence threshold

            # Analyze results
            accident_detected = False
            max_confidence = 0.0
            detected_classes = []
            vehicles = []
            emergency_vehicles = []

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = model.names[cls].lower()

                    # Get bounding box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    box_center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    box_area = (x2 - x1) * (y2 - y1)

                    # Categorize detections
                    vehicle_classes = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']
                    emergency_classes = ['fire hydrant', 'stop sign']  # These might indicate emergency situations

                    if class_name in vehicle_classes:
                        vehicles.append({
                            'class': class_name,
                            'confidence': conf,
                            'bbox': (x1, y1, x2, y2),
                            'center': box_center,
                            'area': box_area
                        })
                    elif class_name in emergency_classes:
                        emergency_vehicles.append({
                            'class': class_name,
                            'confidence': conf,
                            'bbox': (x1, y1, x2, y2)
                        })

                    detected_classes.append(class_name)

            # Accident detection heuristics
            accident_reasons = []

            # 1. Multiple vehicles in close proximity (potential collision)
            if len(vehicles) >= 2:
                for i, veh1 in enumerate(vehicles):
                    for j, veh2 in enumerate(vehicles[i+1:], i+1):
                        # Calculate distance between vehicle centers
                        dist = ((veh1['center'][0] - veh2['center'][0])**2 +
                               (veh1['center'][1] - veh2['center'][1])**2)**0.5

                        # Calculate overlap or proximity
                        x1_overlap = max(veh1['bbox'][0], veh2['bbox'][0])
                        y1_overlap = max(veh1['bbox'][1], veh2['bbox'][1])
                        x2_overlap = min(veh1['bbox'][2], veh2['bbox'][2])
                        y2_overlap = min(veh1['bbox'][3], veh2['bbox'][3])

                        overlap_area = max(0, x2_overlap - x1_overlap) * max(0, y2_overlap - y1_overlap)
                        min_area = min(veh1['area'], veh2['area'])

                        # If significant overlap or very close proximity
                        if overlap_area > min_area * 0.1 or dist < min(width, height) * 0.15:
                            accident_detected = True
                            confidence = max(veh1['confidence'], veh2['confidence'])
                            max_confidence = max(max_confidence, confidence)
                            accident_reasons.append("Multiple vehicles in close proximity")
                            break
                    if accident_detected:
                        break

            # 2. Emergency vehicles present (indicates accident response)
            if emergency_vehicles:
                accident_detected = True
                max_confidence = max(max_confidence, max(v['confidence'] for v in emergency_vehicles))
                accident_reasons.append("Emergency vehicles detected")

            # 3. Single vehicle in unusual position or orientation (potential accident)
            if len(vehicles) == 1 and not accident_detected:
                veh = vehicles[0]
                # Check if vehicle is tilted or in unusual position
                # This is a simplified check - in practice, you'd analyze orientation
                bbox_width = veh['bbox'][2] - veh['bbox'][0]
                bbox_height = veh['bbox'][3] - veh['bbox'][1]

                # If vehicle appears unusually shaped (potentially damaged)
                aspect_ratio = bbox_width / bbox_height
                if aspect_ratio > 3.0 or aspect_ratio < 0.3:  # Very wide or tall vehicles
                    accident_detected = True
                    max_confidence = max(max_confidence, veh['confidence'] * 0.8)
                    accident_reasons.append("Vehicle in unusual orientation")

            # 4. Low confidence detections might indicate obscured/damaged objects
            low_conf_vehicles = [v for v in vehicles if v['confidence'] < 0.5]
            if low_conf_vehicles and len(vehicles) >= 1:
                accident_detected = True
                max_confidence = max(max_confidence, 0.6)  # Moderate confidence for potential accident
                accident_reasons.append("Unclear vehicle detection (possible damage)")

            # Update image with accident detection results
            if accident_detected:
                # Add accident warning to image
                cv2.putText(img, "ACCIDENT DETECTED!", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                if accident_reasons:
                    cv2.putText(img, f"Reason: {accident_reasons[0]}", (50, 100),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

                # Redraw all bounding boxes in RED for accident
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)  # Red boxes

            # Save annotated image
            output_path = image_path.replace('.', '_detected.')
            cv2.imwrite(output_path, img)

            return {
                'accident_detected': accident_detected,
                'confidence': max_confidence,
                'classes': detected_classes,
                'annotated_image': output_path,
                'reasons': accident_reasons if accident_detected else []
            }

        except Exception as e:
            print(f"Detection error: {e}")
            return {
                'accident_detected': False,
                'confidence': 0.0,
                'classes': [],
                'annotated_image': image_path,
                'reasons': []
            }

    def detect_accident_video(self, video_path, model_name='yolov8', output_path=None):
        """Detect accidents in video using specified YOLO model"""
        try:
            # Select model
            model = self.models.get(model_name, self.models['yolov8'])

            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError("Could not open video file")

            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Prepare output video
            if output_path is None:
                # Change extension to .avi for XVID codec compatibility
                base_name = video_path.rsplit('.', 1)[0]
                output_path = f"{base_name}_detected.avi"
            # Use XVID codec for better browser compatibility
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            accident_frames = []
            frame_count = 0
            accident_detected_overall = False
            max_confidence_overall = 0.0

            print(f"Processing video: {total_frames} frames")

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Process every 10th frame for efficiency (adjust as needed)
                if frame_count % 10 == 0:
                    # Run detection on frame
                    results = model(frame, conf=0.3, verbose=False)

                    # Analyze results for this frame
                    accident_detected = False
                    vehicles = []
                    emergency_vehicles = []

                    for result in results:
                        boxes = result.boxes
                        for box in boxes:
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = model.names[cls].lower()

                            # Get bounding box coordinates
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            box_center = ((x1 + x2) / 2, (y1 + y2) / 2)
                            box_area = (x2 - x1) * (y2 - y1)

                            # Categorize detections
                            vehicle_classes = ['car', 'truck', 'bus', 'motorcycle', 'bicycle']
                            emergency_classes = ['fire hydrant', 'stop sign']

                            if class_name in vehicle_classes:
                                vehicles.append({
                                    'class': class_name,
                                    'confidence': conf,
                                    'bbox': (x1, y1, x2, y2),
                                    'center': box_center,
                                    'area': box_area
                                })
                            elif class_name in emergency_classes:
                                emergency_vehicles.append({
                                    'class': class_name,
                                    'confidence': conf,
                                    'bbox': (x1, y1, x2, y2)
                                })

                            # Draw bounding box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            label = f"{class_name}: {conf:.2f}"
                            cv2.putText(frame, label, (x1, y1 - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Accident detection heuristics for this frame
                    if len(vehicles) >= 2:
                        for i, veh1 in enumerate(vehicles):
                            for j, veh2 in enumerate(vehicles[i+1:], i+1):
                                # Calculate distance between vehicle centers
                                dist = ((veh1['center'][0] - veh2['center'][0])**2 +
                                       (veh1['center'][1] - veh2['center'][1])**2)**0.5

                                # Calculate overlap
                                x1_overlap = max(veh1['bbox'][0], veh2['bbox'][0])
                                y1_overlap = max(veh1['bbox'][1], veh2['bbox'][1])
                                x2_overlap = min(veh1['bbox'][2], veh2['bbox'][2])
                                y2_overlap = min(veh1['bbox'][3], veh2['bbox'][3])

                                overlap_area = max(0, x2_overlap - x1_overlap) * max(0, y2_overlap - y1_overlap)
                                min_area = min(veh1['area'], veh2['area'])

                                # If significant overlap or very close proximity
                                if overlap_area > min_area * 0.1 or dist < min(width, height) * 0.15:
                                    accident_detected = True
                                    confidence = max(veh1['confidence'], veh2['confidence'])
                                    max_confidence_overall = max(max_confidence_overall, confidence)
                                    accident_frames.append(frame_count)
                                    break
                            if accident_detected:
                                break

                    # Emergency vehicles
                    if emergency_vehicles and not accident_detected:
                        accident_detected = True
                        max_confidence_overall = max(max_confidence_overall, max(v['confidence'] for v in emergency_vehicles))
                        accident_frames.append(frame_count)

                    # Update frame with accident detection results
                    if accident_detected:
                        accident_detected_overall = True
                        # Add accident warning to frame
                        cv2.putText(frame, "ACCIDENT DETECTED!", (50, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

                        # Redraw all bounding boxes in RED for accident
                        for result in results:
                            boxes = result.boxes
                            for box in boxes:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)  # Red boxes

                    # Add frame info
                    cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (width-200, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Write frame to output video
                out.write(frame)

                # Progress update
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")

            cap.release()
            out.release()

            return {
                'accident_detected': accident_detected_overall,
                'confidence': max_confidence_overall,
                'accident_frames': accident_frames,
                'total_frames': total_frames,
                'annotated_video': output_path
            }

        except Exception as e:
            print(f"Video detection error: {e}")
            return {
                'accident_detected': False,
                'confidence': 0.0,
                'accident_frames': [],
                'total_frames': 0,
                'annotated_video': video_path
            }

# Initialize detector
detector = AccidentDetector()

# ============== EMAIL FUNCTIONS ==============

def send_email_alert(image_path, detection_result, confidence):
    """Send email alert to admin when accident is detected"""
    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_CONFIG['sender_email']
        msg['To'] = EMAIL_CONFIG['admin_email']
        msg['Subject'] = '🚨 ACCIDENT DETECTED - Immediate Action Required'
        
        # Email body
        body = f"""
        <html>
        <body style="font-family: Arial, sans-serif;">
            <h2 style="color: #e74c3c;">⚠️ ACCIDENT DETECTION ALERT</h2>
            <p><strong>An accident has been detected by the automated monitoring system.</strong></p>
            
            <div style="background-color: #f8d7da; padding: 15px; border-left: 4px solid #dc3545; margin: 20px 0;">
                <h3 style="margin-top: 0;">Detection Details:</h3>
                <ul>
                    <li><strong>Detection Status:</strong> {detection_result}</li>
                    <li><strong>Confidence Level:</strong> {confidence:.2%}</li>
                    <li><strong>Timestamp:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</li>
                    <li><strong>Location:</strong> [Configure GPS coordinates]</li>
                </ul>
            </div>
            
            <p><strong>Action Required:</strong></p>
            <ol>
                <li>Verify the incident through the attached image</li>
                <li>Dispatch emergency services if confirmed</li>
                <li>Update incident log in the system</li>
            </ol>
            
            <p style="color: #7f8c8d; font-size: 12px; margin-top: 30px;">
                This is an automated alert from the Accident Detection System.<br>
                Developed by: Anuj Deshmukh<br>
                System Version: 1.0
            </p>
        </body>
        </html>
        """
        
        msg.attach(MIMEText(body, 'html'))
        
        # Attach image
        if os.path.exists(image_path):
            with open(image_path, 'rb') as f:
                img_data = f.read()
                image = MIMEImage(img_data, name=os.path.basename(image_path))
                msg.attach(image)
        
        # Send email
        with smtplib.SMTP(EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port']) as server:
            server.starttls()
            server.login(EMAIL_CONFIG['sender_email'], EMAIL_CONFIG['sender_password'])
            server.send_message(msg)
        
        print("✓ Alert email sent successfully")
        return True
        
    except Exception as e:
        print(f"✗ Failed to send email: {e}")
        return False

# ============== HELPER FUNCTIONS ==============

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============== ROUTES ==============

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration"""
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        # Hash password
        hashed_password = generate_password_hash(password)
        
        # Save to database
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    "INSERT INTO users (username, email, password) VALUES (%s, %s, %s)",
                    (username, email, hashed_password)
                )
                conn.commit()
                flash('Registration successful! Please login.', 'success')
                return redirect(url_for('login'))
            except mysql.connector.Error as err:
                flash(f'Registration failed: {err}', 'danger')
            finally:
                cursor.close()
                conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login"""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        if conn:
            cursor = conn.cursor(dictionary=True)
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            cursor.close()
            conn.close()
            
            if user and check_password_hash(user['password'], password):
                session['user_id'] = user['id']
                session['username'] = user['username']
                flash('Login successful!', 'success')
                return redirect(url_for('prediction'))
            else:
                flash('Invalid username or password', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/prediction', methods=['GET', 'POST'])
def prediction():
    """Prediction page - upload and detect accidents"""
    if 'user_id' not in session:
        flash('Please login first', 'warning')
        return redirect(url_for('login'))

    if request.method == 'POST':
        # Check if file is present
        if 'file' not in request.files:
            flash('No file uploaded', 'danger')
            return redirect(request.url)

        file = request.files['file']
        model_choice = request.form.get('model', 'yolov8')

        if file.filename == '':
            flash('No file selected', 'danger')
            return redirect(request.url)

        if file and allowed_file(file.filename):
            # Save uploaded file
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Determine file type and run appropriate detection
            file_extension = filename.rsplit('.', 1)[1].lower()
            video_extensions = ['mp4', 'avi', 'mov', 'mkv']

            if file_extension in video_extensions:
                # Video detection
                result = detector.detect_accident_video(filepath, model_choice)
                media_type = 'video'
            else:
                # Image detection
                result = detector.detect_accident(filepath, model_choice)
                media_type = 'image'

            # Save to database
            conn = get_db_connection()
            if conn:
                cursor = conn.cursor()
                cursor.execute(
                    """INSERT INTO detections
                       (user_id, image_path, detection_result, confidence, model_used)
                       VALUES (%s, %s, %s, %s, %s)""",
                    (session['user_id'], filepath,
                     'Accident Detected' if result['accident_detected'] else 'No Accident',
                     result['confidence'], model_choice)
                )
                conn.commit()
                cursor.close()
                conn.close()

            # Send email if accident detected
            if result['accident_detected']:
                send_email_alert(filepath, 'Accident Detected', result['confidence'])

            return render_template('result.html',
                                 result=result,
                                 media_path=result['annotated_image'] if media_type == 'image' else result['annotated_video'],
                                 original_path=filepath,
                                 model_used=model_choice,
                                 media_type=media_type,
                                 now=datetime.now)

    return render_template('prediction.html')

@app.route('/history')
def history():
    """View detection history"""
    if 'user_id' not in session:
        flash('Please login first', 'warning')
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    detections = []
    
    if conn:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """SELECT * FROM detections 
               WHERE user_id = %s 
               ORDER BY detected_at DESC 
               LIMIT 50""",
            (session['user_id'],)
        )
        detections = cursor.fetchall()
        cursor.close()
        conn.close()
    
    return render_template('history.html', detections=detections)

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

# ============== ERROR HANDLERS ==============

@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500

# ============== MAIN ==============

if __name__ == '__main__':
    print("=" * 60)
    print("ACCIDENT DETECTION AND ALERT SYSTEM")
    print("Initializing...")
    print("=" * 60)
    
    # Initialize database
    init_database()
    
    # Start Flask app
    print("\n✓ System ready!")
    print("✓ Access the application at: http://localhost:5000")
    print("=" * 60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)