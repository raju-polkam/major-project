# TODO: Make Accident Detection System Runnable

## Step 1: Install Python Dependencies
- [x] Install dependencies from requirements.txt using pip

## Step 2: Set Up MySQL Database
- [ ] Ensure MySQL is installed and running (e.g., via XAMPP)
- [ ] Execute database.sql script to create the database schema

## Step 3: Create Configuration File
- [x] Copy config_example.py to config.py
- [x] Update config.py with appropriate settings (placeholders for credentials)

## Step 4: Verify Directories and Models
- [x] Ensure static/uploads directory exists
- [x] Ensure models directory exists
- [x] Verify yolov8n.pt model is present

## Step 5: Run Flask Application
- [x] Start the Flask app (python app.py)
- [x] Verify the app starts without errors
- [x] Test basic functionality (access home page)

## Step 6: Test Core Features
- [x] Test user registration and login
- [x] Test image upload and accident detection
- [x] Verify database operations
- [ ] Check email alerts (if configured)
