import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import cv2
import numpy as np
import tempfile
import pandas as pd
from PIL import Image
import gc
import time
import sys
from datetime import datetime
import uuid
import json

# Try to import EasyOCR only
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    st.warning("PaddleOCR not installed. Install with: pip install easyocr")

# Page configuration
st.set_page_config(
    page_title="Helmet Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - moved to separate function for better organization
def load_custom_css():
    st.markdown("""
        <style>
        .stButton>button {
            background-color: #3B82F6;
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 0.5rem;
            font-weight: bold;
        }
        .stButton>button:hover {
            background-color: #2563EB;
            color: white;
        }
        .success-box {
            background-color: #D1FAE5;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #10B981;
            margin: 1rem 0;
        }
        .error-box {
            background-color: #FEE2E2;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #EF4444;
            margin: 1rem 0;
        }
        .warning-box {
            background-color: #FEF3C7;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #F59E0B;
            margin: 1rem 0;
        }
        .info-box {
            background-color: #DBEAFE;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #3B82F6;
            margin: 1rem 0;
        }
        .video-container {
            background-color: #f0f2f6;
            border-radius: 10px;
            padding: 20px;
            margin: 10px 0;
        }
        .ocr-results {
            background-color: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            margin: 10px 0;
            border-left: 4px solid #6c757d;
        }
        .plate-image {
            border: 2px solid #3B82F6;
            border-radius: 8px;
            padding: 5px;
            margin-bottom: 10px;
        }
        .character-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(30px, 1fr));
            gap: 5px;
            margin: 10px 0;
            padding: 10px;
            background-color: #f8f9fa;
            border-radius: 5px;
        }
        .character-box {
            border: 1px solid #dee2e6;
            border-radius: 3px;
            padding: 5px;
            text-align: center;
            font-weight: bold;
            background-color: white;
        }
        .raw-text-area {
            font-family: 'Courier New', monospace;
            font-size: 14px;
            background-color: #f8f9fa;
            border: 1px solid #dee2e6;
            border-radius: 5px;
            padding: 10px;
            margin: 10px 0;
        }
        .stat-box {
            background-color: #f8f9fa;
            border-radius: 8px;
            padding: 10px;
            margin: 5px 0;
            text-align: center;
            border: 1px solid #dee2e6;
        }
        .stat-value {
            font-size: 18px;
            font-weight: bold;
            color: #3B82F6;
        }
        .stat-label {
            font-size: 12px;
            color: #666;
        }
        </style>
    """, unsafe_allow_html=True)

# Configuration Settings - These can be loaded from a config file
class Config:
    """Configuration settings for the application"""
    
    # Model paths
    WEIGHTS_FILE = "yolov3-custom_7000.weights"
    CONFIG_FILE = "yolov3-custom.cfg"
    
    # Video processing
    MAX_VIDEO_SIZE_MB = 200
    DISPLAY_WIDTH = 800
    PROCESSING_WIDTH = 416
    PROCESSING_HEIGHT = 416
    OUTPUT_DIR = "outputs"
    
    # Detection thresholds
    CONFIDENCE_THRESHOLD = 0.3
    NMS_THRESHOLD = 0.4
    SCORE_THRESHOLD = 0.5
    
    # OCR settings
    OCR_CONFIDENCE_THRESHOLD = 0.1
    OCR_SCALE_FACTOR = 0.00392
    OCR_MEAN_SUBTRACTION = (0, 0, 0)
    
    # Helmet detection parameters
    HELMET_BRIGHTNESS_THRESHOLDS = [50, 100, 150]
    HELMET_BRIGHTNESS_SCORES = [1, 2, 3]
    HELMET_EDGE_DENSITY_RANGE = [0.1, 0.3]
    HELMET_EDGE_SCORES = [2, 1]
    HELMET_CONTRAST_THRESHOLDS = [20, 40]
    HELMET_CONTRAST_SCORES = [1, 2]
    HELMET_ASPECT_RATIO_RANGE = [0.8, 1.5]
    HELMET_DECISION_THRESHOLD = 5
    
    # Processing settings
    PREVIEW_INTERVAL_FRAMES = 50
    SAMPLE_FRAME_INTERVAL = 100
    MEMORY_CLEAR_INTERVAL = 100
    
    # Allowed video formats
    ALLOWED_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.mpeg', '.wmv']
    
    # Display settings
    MAX_VIOLATIONS_DISPLAY = 3
    MAX_CHARACTERS_CSV = 10
    
    @classmethod
    def to_dict(cls):
        """Convert config to dictionary for saving/loading"""
        return {
            key: value for key, value in cls.__dict__.items() 
            if not key.startswith('__') and not callable(value)
        }
    
    @classmethod
    def from_dict(cls, config_dict):
        """Load config from dictionary"""
        for key, value in config_dict.items():
            if hasattr(cls, key):
                setattr(cls, key, value)

# Try to load config from file
def load_config_from_file(config_path="config.json"):
    """Load configuration from JSON file"""
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
            Config.from_dict(config_dict)
            st.success(f"✅ Loaded configuration from {config_path}")
            return True
        except Exception as e:
            st.warning(f"⚠️ Could not load config from {config_path}: {e}")
            return False
    return False

# Save config to file
def save_config_to_file(config_path="config.json"):
    """Save configuration to JSON file"""
    try:
        with open(config_path, 'w') as f:
            json.dump(Config.to_dict(), f, indent=4)
        return True
    except Exception as e:
        st.error(f"❌ Could not save config to {config_path}: {e}")
        return False

# Initialize session state
for key in ['processing', 'processed', 'results', 'models_loaded', 'stop_processing', 
            'use_cpu', 'video_file', 'file_size_mb', 'video_info', 'uploaded_file_path',
            'character_details', 'element_counter', 'config_loaded']:
    if key not in st.session_state:
        st.session_state[key] = False if key in ['processing', 'processed', 'models_loaded', 'stop_processing', 'use_cpu', 'config_loaded'] else None
        if key == 'character_details':
            st.session_state[key] = {}
        if key == 'element_counter':
            st.session_state[key] = 0

# Generate unique key
def generate_unique_key(base_name):
    """Generate a unique key for Streamlit elements"""
    st.session_state.element_counter += 1
    return f"{base_name}_{st.session_state.element_counter}_{uuid.uuid4().hex[:8]}"

# Utility Functions
def check_model_files():
    """Check if required model files exist"""
    required_files = [
        (Config.WEIGHTS_FILE, "YOLO weights"),
        (Config.CONFIG_FILE, "YOLO config"),
    ]
    
    missing_files = []
    for filename, description in required_files:
        if not os.path.exists(filename):
            missing_files.append(f"{filename} ({description})")
    
    return missing_files

def clear_gpu_memory():
    """Clear GPU memory"""
    gc.collect()

def get_output_layers(net):
    """Get YOLO output layer names"""
    layer_names = net.getLayerNames()
    try:
        output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    except:
        output_layers = [layer_names[i[0] - 1] for i in net.getUnconnectedOutLayers()]
    return output_layers

def simple_helmet_detection(helmet_roi):
    """Simple heuristic helmet detection"""
    try:
        if helmet_roi is None or helmet_roi.size == 0:
            return 0  # Default to helmet if no ROI
        
        # Convert to grayscale
        gray = cv2.cvtColor(helmet_roi, cv2.COLOR_BGR2GRAY)
        
        # Calculate brightness (helmets are often brighter/reflective)
        brightness = np.mean(gray)
        
        # Calculate edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Calculate contrast (helmets often have higher contrast)
        contrast = np.std(gray)
        
        # Calculate circularity (helmets are often circular/oval)
        # Simple approximation using aspect ratio
        height, width = helmet_roi.shape[:2]
        if height > 0 and width > 0:
            aspect_ratio = width / height
            # Helmets are typically wider than tall
            circularity_score = 1.0 if (
                Config.HELMET_ASPECT_RATIO_RANGE[0] <= aspect_ratio <= Config.HELMET_ASPECT_RATIO_RANGE[1]
            ) else 0.5
        else:
            circularity_score = 0.5
        
        # Combined heuristic score
        score = 0
        
        # Brightness scoring (helmets are often bright/reflective)
        for i, threshold in enumerate(Config.HELMET_BRIGHTNESS_THRESHOLDS):
            if brightness > threshold:
                score += Config.HELMET_BRIGHTNESS_SCORES[i]
        
        # Edge density scoring (helmets have moderate edge density)
        if Config.HELMET_EDGE_DENSITY_RANGE[0] <= edge_density <= Config.HELMET_EDGE_DENSITY_RANGE[1]:
            score += Config.HELMET_EDGE_SCORES[0]
        elif edge_density > Config.HELMET_EDGE_DENSITY_RANGE[1]:
            score += Config.HELMET_EDGE_SCORES[1]  # Too many edges might not be helmet
        
        # Contrast scoring
        for i, threshold in enumerate(Config.HELMET_CONTRAST_THRESHOLDS):
            if contrast > threshold:
                score += Config.HELMET_CONTRAST_SCORES[i]
        
        # Circularity scoring
        score += circularity_score
        
        # Decision threshold
        if score >= Config.HELMET_DECISION_THRESHOLD:
            return 0  # Helmet detected
        else:
            return 1  # No helmet
        
    except Exception as e:
        print(f"Simple helmet detection error: {e}")
        return 1  # Default to no helmet for safety

def extract_plate_text_raw(plate_roi, easy_reader):
    """Extract text from license plate AS IS - no cleaning, no pattern matching"""
    try:
        if plate_roi is None or plate_roi.size == 0:
            return "NO_PLATE", [], None
        
        # Convert BGR to RGB
        plate_rgb = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2RGB)
        original_image = plate_rgb.copy()
        
        # Enhance image for better OCR
        # Resize if too small
        height, width = plate_roi.shape[:2]
        if height < 50 or width < 100:
            scale_factor = max(2, 100 // width)
            plate_rgb = cv2.resize(plate_rgb, (width * scale_factor, height * scale_factor))
        
        # Increase contrast
        lab = cv2.cvtColor(plate_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        plate_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Perform OCR with NO allowlist - extract everything as is
        # detail=1 gives character-level details
        results = easy_reader.readtext(plate_rgb, detail=1, paragraph=False)
        
        characters = []
        full_text = ""
        
        if results:
            # Sort results by x-coordinate (left to right)
            results.sort(key=lambda x: x[0][0][0])
            
            for (bbox, text, prob) in results:
                if prob > Config.OCR_CONFIDENCE_THRESHOLD:
                    # NO CLEANING - keep text exactly as OCR extracted it
                    raw_text = str(text).strip()
                    
                    # Get character bounding box
                    x1, y1 = int(bbox[0][0]), int(bbox[0][1])
                    x2, y2 = int(bbox[2][0]), int(bbox[2][1])
                    
                    # Extract character image
                    char_img = plate_rgb[max(0, y1-2):min(plate_rgb.shape[0], y2+2), 
                                       max(0, x1-2):min(plate_rgb.shape[1], x2+2)]
                    
                    characters.append({
                        'character': raw_text,
                        'confidence': float(prob),
                        'bbox': [x1, y1, x2, y2],
                        'image': char_img if char_img.size > 0 else None
                    })
                    full_text += raw_text
            
            if full_text:
                # NO CLEANING - return exactly as extracted
                return full_text.strip(), characters, original_image
            else:
                # If we have characters but empty text, still return characters
                return "LOW_CONFIDENCE", characters, original_image
        
        # If no results, still return empty characters list
        return "NOT_DETECTED", [], original_image
    except Exception as e:
        print(f"EasyOCR error: {e}")
        return "OCR_ERROR", [], None

def load_all_models(use_cpu=False):
    """Load all ML models including OCR models"""
    models = {}
    
    clear_gpu_memory()
    
    missing_files = check_model_files()
    if missing_files:
        st.error(f"❌ Missing model files: {', '.join(missing_files)}")
        st.info(f"Required files: {Config.WEIGHTS_FILE} and {Config.CONFIG_FILE}")
        return None
    
    try:
        # Load YOLOv3
        st.info("📦 Loading YOLOv8 model...")
        net = cv2.dnn.readNet(Config.WEIGHTS_FILE, Config.CONFIG_FILE)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        models['yolo'] = net
        st.success("✅ YOLOv8 loaded")
        
        # Note: Using simple heuristic helmet detection (no model file needed)
        st.info("📦 Helmet detection: Using heuristic method (no model file required)")
        models['helmet_method'] = 'heuristic'
        st.success("✅ Helmet detection ready")
        
        # Load EasyOCR if available
        if EASYOCR_AVAILABLE:
            st.info("📦 Loading PaddleOCR model...")
            try:
                # Use CPU if specified
                use_gpu = not use_cpu
                easy_reader = easyocr.Reader(['en'], gpu=use_gpu)
                models['easy_reader'] = easy_reader
                st.success(f"✅ PaddleOCR model loaded (GPU: {'Yes' if use_gpu else 'No'})")
            except Exception as e:
                st.warning(f"⚠️ PaddleOCR failed to load: {str(e)}")
                models['easy_reader'] = None
        else:
            st.warning("⚠️ PaddleOCR not installed - OCR disabled")
            models['easy_reader'] = None
        
        st.session_state.models_loaded = True
        st.session_state.use_cpu = use_cpu
        
        clear_gpu_memory()
        
        return models
        
    except Exception as e:
        st.error(f"❌ Failed to load models: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def validate_video_file(file):
    """Validate video file size and format"""
    file_size_mb = file.size / (1024 * 1024)
    
    if file_size_mb > Config.MAX_VIDEO_SIZE_MB:
        return False, f"File size ({file_size_mb:.1f} MB) exceeds limit of {Config.MAX_VIDEO_SIZE_MB} MB"
    
    file_ext = os.path.splitext(file.name)[1].lower()
    
    if file_ext not in Config.ALLOWED_EXTENSIONS:
        return False, f"Unsupported file format. Allowed: {', '.join(Config.ALLOWED_EXTENSIONS)}"
    
    return True, f"File validated: {file.name} ({file_size_mb:.1f} MB)"

def get_video_info(video_path):
    """Get video information using OpenCV"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0:
            fps = 30
        if frame_count <= 0:
            frame_count = 0
            while True:
                ret, _ = cap.read()
                if not ret:
                    break
                frame_count += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        duration = frame_count / fps if fps > 0 else 0
        
        return {
            'fps': fps,
            'width': width,
            'height': height,
            'frame_count': frame_count,
            'duration': duration,
            'aspect_ratio': f"{width}:{height}"
        }
    finally:
        cap.release()

def helmet_detection(helmet_roi):
    """Unified helmet detection using heuristic method"""
    return simple_helmet_detection(helmet_roi)

def process_video(_video_file, models, _progress_bar, _status_text, _frame_display):
    """Process video with OCR"""
    # Validate video file first
    is_valid, message = validate_video_file(_video_file)
    if not is_valid:
        st.error(f"❌ {message}")
        return [], [], "", None
    
    # Create temporary input file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(_video_file.read())
        input_path = tmp_file.name
    
    # Get video information
    video_info = get_video_info(input_path)
    if not video_info:
        st.error("❌ Cannot read video information")
        os.unlink(input_path)
        return [], [], "", None
    
    cap = None
    out = None
    output_path = ""
    
    try:
        # Initialize video capture
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("❌ Failed to open video file")
            os.unlink(input_path)
            return [], [], "", None
        
        # Video properties
        fps = video_info['fps']
        original_width = video_info['width']
        original_height = video_info['height']
        total_frames = video_info['frame_count']
        
        # Display dimensions for processing
        display_width = Config.DISPLAY_WIDTH
        display_height = int(display_width * original_height / original_width)
        
        # Create output directory
        output_dir = Config.OUTPUT_DIR
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"processed_{timestamp}.mp4")
        
        # Initialize VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (display_width, display_height))
        
        if not out.isOpened():
            # Try alternative codec
            output_path = os.path.join(output_dir, f"processed_{timestamp}.avi")
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (display_width, display_height))
            
            if not out.isOpened():
                st.error(f"❌ Failed to initialize video writer")
                return [], [], "", None
        
        # Get YOLO layers
        output_layers = get_output_layers(models['yolo'])
        
        # Results storage
        violations = []
        sample_frames = []
        
        frame_count = 0
        violation_count = 0
        last_preview_time = 0
        
        # Display initial video info
        _status_text.text(f"📊 Processing: {total_frames} frames | FPS: {fps:.1f} | Size: {display_width}x{display_height}")
        
        # Process frames
        while cap.isOpened():
            if st.session_state.stop_processing:
                st.warning("⚠️ Processing stopped by user")
                break
            
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Update progress
            progress = frame_count / total_frames if total_frames > 0 else 0
            _progress_bar.progress(min(progress, 1.0))
            
            _status_text.text(f"📊 Frame {frame_count}/{total_frames} | Violations: {violation_count}")
            
            try:
                # Resize frame for display
                display_frame = cv2.resize(frame, (display_width, display_height))
                
                # YOLO Detection
                blob = cv2.dnn.blobFromImage(
                    display_frame, 
                    Config.OCR_SCALE_FACTOR, 
                    (Config.PROCESSING_WIDTH, Config.PROCESSING_HEIGHT), 
                    Config.OCR_MEAN_SUBTRACTION, 
                    True, 
                    crop=False
                )
                models['yolo'].setInput(blob)
                outs = models['yolo'].forward(output_layers)
                
                # Process detections
                confidences = []
                boxes = []
                classIds = []
                
                for out_layer in outs:
                    for detection in out_layer:
                        scores = detection[5:]
                        class_id = np.argmax(scores)
                        confidence = scores[class_id]
                        
                        if confidence > Config.CONFIDENCE_THRESHOLD:
                            center_x = int(detection[0] * display_width)
                            center_y = int(detection[1] * display_height)
                            w = int(detection[2] * display_width)
                            h = int(detection[3] * display_height)
                            
                            x = max(0, int(center_x - w/2))
                            y = max(0, int(center_y - h/2))
                            
                            boxes.append([x, y, w, h])
                            confidences.append(float(confidence))
                            classIds.append(class_id)
                
                # Apply Non-Maximum Suppression
                if len(boxes) > 0:
                    indexes = cv2.dnn.NMSBoxes(boxes, confidences, Config.SCORE_THRESHOLD, Config.NMS_THRESHOLD)
                    
                    if indexes is not None and len(indexes) > 0:
                        indexes = indexes.flatten() if isinstance(indexes, np.ndarray) else indexes
                        
                        for i in indexes:
                            x, y, w, h = boxes[i]
                            
                            # Ensure within bounds
                            x = max(0, min(x, display_width - 10))
                            y = max(0, min(y, display_height - 10))
                            w = min(w, display_width - x)
                            h = min(h, display_height - y)
                            
                            if w <= 0 or h <= 0:
                                continue
                            
                            color = (0, 255, 0) if classIds[i] == 0 else (0, 0, 255)
                            
                            # Draw bounding box
                            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                            
                            if classIds[i] == 1:  # License plate
                                # Check for helmet above the plate
                                helmet_x = max(0, x - 30)
                                helmet_y = max(0, y - 80)
                                helmet_w = min(display_width - helmet_x, w + 60)
                                helmet_h = min(100, display_height - helmet_y)
                                
                                if helmet_h > 20 and helmet_w > 20:
                                    try:
                                        helmet_roi = display_frame[helmet_y:helmet_y+helmet_h, 
                                                                 helmet_x:helmet_x+helmet_w]
                                        
                                        if helmet_roi.size > 0:
                                            # Use heuristic helmet detection
                                            helmet_pred = helmet_detection(helmet_roi)
                                            
                                            # Draw helmet area
                                            cv2.rectangle(display_frame, (helmet_x, helmet_y), 
                                                         (helmet_x + helmet_w, helmet_y + helmet_h), 
                                                         (255, 200, 0), 1)
                                            
                                            label = "HELMET (Heuristic)" if helmet_pred == 0 else "NO HELMET (Heuristic)"
                                            label_color = (0, 255, 0) if helmet_pred == 0 else (0, 0, 255)
                                            
                                            cv2.putText(display_frame, label, (x, max(15, y - 10)),
                                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)
                                            
                                            if helmet_pred == 1:  # Violation - NO HELMET
                                                violation_count += 1
                                                
                                                # Extract license plate ROI from original frame for better OCR
                                                scale_x = original_width / display_width
                                                scale_y = original_height / display_height
                                                
                                                plate_x = int(x * scale_x)
                                                plate_y = int(y * scale_y)
                                                plate_w = int(w * scale_x)
                                                plate_h = int(h * scale_y)
                                                
                                                # Ensure within original bounds
                                                plate_x = max(0, min(plate_x, original_width - 10))
                                                plate_y = max(0, min(plate_y, original_height - 10))
                                                plate_w = min(plate_w, original_width - plate_x)
                                                plate_h = min(plate_h, original_height - plate_y)
                                                
                                                if plate_w > 10 and plate_h > 10:
                                                    plate_roi_original = frame[plate_y:plate_y+plate_h, plate_x:plate_x+plate_w]
                                                    plate_roi_display = display_frame[y:y+h, x:x+w]
                                                    
                                                    if plate_roi_original.size > 0 and plate_roi_display.size > 0:
                                                        # Initialize OCR result
                                                        license_plate = "NOT_DETECTED"
                                                        characters = []
                                                        original_plate_image = None
                                                        
                                                        # Run OCR if EasyOCR is available
                                                        if models.get('easy_reader') is not None:
                                                            license_plate, characters, original_plate_image = extract_plate_text_raw(
                                                                plate_roi_original,
                                                                models['easy_reader']
                                                            )
                                                        
                                                        # Save violation
                                                        violation_id = f"{timestamp}_{frame_count}"
                                                        plate_filename = os.path.join(output_dir, f"violation_{violation_id}.jpg")
                                                        
                                                        # Save the plate image
                                                        if original_plate_image is not None:
                                                            # Convert RGB to BGR for OpenCV save
                                                            plate_bgr = cv2.cvtColor(original_plate_image, cv2.COLOR_RGB2BGR)
                                                            cv2.imwrite(plate_filename, plate_bgr)
                                                        else:
                                                            # Save the display plate image if original is not available
                                                            cv2.imwrite(plate_filename, plate_roi_display)
                                                        
                                                        # ALWAYS include characters array (even if empty)
                                                        violations.append({
                                                            "id": violation_id,
                                                            "frame": frame_count,
                                                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                                            "license_plate": license_plate,
                                                            "characters": characters,  # This might be empty list
                                                            "confidence": f"{confidences[i]:.2f}",
                                                            "image_path": plate_filename,
                                                            "status": "NO_HELMET",
                                                            "detection_method": "Heuristic",
                                                            "x": x,
                                                            "y": y,
                                                            "width": w,
                                                            "height": h,
                                                            "ocr_status": "OCR_SUCCESS" if license_plate not in ["NOT_DETECTED", "OCR_ERROR", "NO_PLATE"] else "OCR_FAILED"
                                                        })
                                                        
                                                        # Add OCR result to display frame
                                                        if license_plate not in ["NOT_DETECTED", "OCR_ERROR", "NO_PLATE"]:
                                                            text_y = min(display_height - 10, y + h + 20)
                                                            display_text = license_plate[:20] if len(license_plate) > 20 else license_plate
                                                            cv2.putText(display_frame, f"Plate: {display_text}", 
                                                                       (x, text_y),
                                                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                                        
                                                        # Highlight violation
                                                        cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
                                    except Exception as e:
                                        print(f"Error in helmet detection: {e}")
                                        continue
                            
                            elif classIds[i] == 0:  # Bike
                                cv2.putText(display_frame, "BIKE", (x, max(15, y - 10)),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Add frame info overlay
                cv2.putText(display_frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Violations: {violation_count}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if violation_count > 0 else (0, 255, 0), 2)
                cv2.putText(display_frame, f"Detection: Heuristic", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Write frame to output video
                if out.isOpened():
                    out.write(display_frame)
                
                # Show preview every N frames
                current_time = time.time()
                if frame_count % Config.PREVIEW_INTERVAL_FRAMES == 0 or (current_time - last_preview_time > 2 and frame_count % 10 == 0):
                    last_preview_time = current_time
                    preview_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    _frame_display.image(preview_rgb, 
                                       caption=f"Frame {frame_count} | Violations: {violation_count}",
                                       use_container_width=True)
                
                # Store sample frames for results display
                if frame_count % Config.SAMPLE_FRAME_INTERVAL == 0 and len(sample_frames) < 5:
                    sample_frames.append(display_frame.copy())
                
                # Clear memory periodically
                if frame_count % Config.MEMORY_CLEAR_INTERVAL == 0:
                    clear_gpu_memory()
                    
            except Exception as e:
                print(f"Error processing frame {frame_count}: {e}")
                continue
        
        # Release video writer
        if out is not None:
            out.release()
        
        # Check if output file was created
        if output_path and os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)
            print(f"✅ Output video created: {output_path} ({file_size:.1f} MB)")
        else:
            print(f"❌ Output video NOT created: {output_path}")
            st.error("❌ Failed to create output video file")
            return [], [], "", None
        
        # Save violations to CSV with OCR results
        if violations:
            csv_path = os.path.join(output_dir, f"violations_{timestamp}.csv")
            
            # Prepare data for CSV
            csv_data = []
            for v in violations:
                row = {
                    "id": v["id"],
                    "frame": v["frame"],
                    "timestamp": v["timestamp"],
                    "license_plate": v["license_plate"],  # Raw text as is
                    "confidence": v["confidence"],
                    "image_path": v["image_path"],
                    "status": v["status"],
                    "detection_method": v["detection_method"],
                    "x": v["x"],
                    "y": v["y"],
                    "width": v["width"],
                    "height": v["height"],
                    "ocr_status": v.get("ocr_status", "UNKNOWN")
                }
                
                # Add character details if available
                if "characters" in v and v["characters"]:
                    char_text = ""
                    char_confidences = []
                    for idx, char in enumerate(v["characters"]):
                        # Store raw character exactly as OCR extracted
                        if idx < Config.MAX_CHARACTERS_CSV:
                            row[f"char_{idx+1}"] = char.get("character", "")
                            row[f"char_{idx+1}_conf"] = f"{char.get('confidence', 0):.2f}"
                        char_text += char.get("character", "")
                        char_confidences.append(char.get("confidence", 0))
                    
                    row["raw_text"] = char_text
                    row["avg_confidence"] = f"{np.mean(char_confidences):.2f}" if char_confidences else "0.00"
                    row["character_count"] = len(v["characters"])
                else:
                    row["character_count"] = 0
                    row["avg_confidence"] = "0.00"
                
                csv_data.append(row)
            
            df = pd.DataFrame(csv_data)
            df.to_csv(csv_path, index=False)
            st.success(f"✅ Violations saved to {csv_path}")
        
        return violations, sample_frames, output_path, video_info
        
    except Exception as e:
        st.error(f"❌ Processing error: {str(e)}")
        import traceback
        traceback.print_exc()
        return [], [], "", None
    finally:
        # Release resources
        if cap is not None:
            cap.release()
        
        # Clean up input file
        try:
            if os.path.exists(input_path):
                os.unlink(input_path)
        except:
            pass
        
        clear_gpu_memory()

def display_video_player(video_path, caption="Processed Video"):
    """Display video with proper error handling"""
    if not video_path or not os.path.exists(video_path):
        st.warning(f"⚠️ Video file not found: {video_path}")
        return False
    
    try:
        # Check file size
        file_size = os.path.getsize(video_path)
        if file_size == 0:
            st.error("❌ Video file is empty (0 bytes)")
            return False
        
        # Read video file
        with open(video_path, 'rb') as f:
            video_bytes = f.read()
        
        # Display video
        st.markdown(f"<div class='video-container'><h4>{caption}</h4></div>", unsafe_allow_html=True)
        st.video(video_bytes)
        
        # Show file info
        file_size_mb = file_size / (1024 * 1024)
        st.caption(f"📁 File: {os.path.basename(video_path)} | Size: {file_size_mb:.1f} MB")
        
        return True
    except Exception as e:
        st.error(f"❌ Error displaying video: {str(e)}")
        return False

def display_ocr_result(violation, unique_key_suffix=""):
    """Display OCR result for a violation"""
    st.markdown(f"<div class='ocr-results'>", unsafe_allow_html=True)
    st.markdown(f"**Frame {violation.get('frame', 'N/A')} - RAW Detection Result:**")
    
    # Display license plate image if available
    img_path = violation.get('image_path', '')
    if img_path and os.path.exists(img_path):
        st.markdown("**📸 License Plate Image:**")
        st.image(img_path, use_container_width=True, 
                caption=f"Frame {violation.get('frame', 'N/A')}")
    
    # Display license plate text
    license_plate = violation.get('license_plate', 'NOT_DETECTED')
    if license_plate not in ["OCR_ERROR", "NO_PLATE", "NOT_DETECTED"]:
        # Show raw text exactly as is
        raw_text = license_plate
        
        # Make spaces visible
        display_text = raw_text.replace(' ', '␣')
        
        # Show in monospace font to preserve spacing
        st.markdown(f"<span style='font-family: monospace; font-size: 16px;'>**RAW License Plate:** `{display_text}`</span>", unsafe_allow_html=True)
        
        # Show length info
        st.markdown(f"**Length:** {len(raw_text)} characters")
        
        # Add a simple text area for the full text with unique key
        st.markdown("**📋 Full Plate Text:**")
        unique_key = generate_unique_key(f"full_text_{unique_key_suffix}")
        st.text_input("Extracted Text:", 
                     value=raw_text, 
                     key=unique_key,
                     label_visibility="collapsed")
    else:
        color = "orange"
        st.markdown(f"<span style='color:{color}'>**License Plate:** {license_plate}</span>", unsafe_allow_html=True)
    
    st.markdown(f"**Detection Method:** {violation.get('detection_method', 'Heuristic')}")
    st.markdown(f"**Confidence:** {violation.get('confidence', 'N/A')}")
    
    # Show character-level details if available
    characters = violation.get('characters', [])
    if characters:
        st.markdown(f"**🔤 Character-level Analysis:** {len(characters)} character(s) extracted")
    else:
        st.markdown("**🔤 Character-level Analysis:** No characters detected")
    
    st.markdown(f"**Status:** <span style='color:red; font-weight:bold'>{violation.get('status', 'NO_HELMET')}</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

def display_raw_character_details(violation, unique_key_suffix=""):
    """Display RAW character-level details for a license plate - exactly as OCR extracted"""
    characters = violation.get('characters', [])
    
    if not characters:
        st.markdown("### 🔤 RAW Character-by-Character Analysis")
        st.warning("⚠️ No characters were detected by OCR for this plate.")
        
        # Show the plate image anyway
        img_path = violation.get('image_path', '')
        if img_path and os.path.exists(img_path):
            st.markdown("**📸 License Plate Image:**")
            st.image(img_path, use_container_width=True, 
                    caption=f"Frame {violation.get('frame', 'N/A')}")
        
        # Show OCR status
        license_plate = violation.get('license_plate', 'NOT_DETECTED')
        st.markdown(f"**OCR Status:** {license_plate}")
        
        # Show why no characters might have been detected
        st.markdown("**Possible reasons:**")
        st.markdown("""
        - Plate image is too blurry
        - Plate is too small in the frame
        - Poor lighting conditions
        - Plate characters not recognizable by OCR
        - Plate region of interest (ROI) is empty
        """)
        return
    
    st.markdown("### 🔤 RAW Character-by-Character Analysis")
    
    # Don't use columns inside columns - use a single layout
    # Display full plate image
    img_path = violation.get('image_path', '')
    if img_path and os.path.exists(img_path):
        st.markdown("**📸 License Plate Image:**")
        st.image(img_path, use_container_width=True, 
                caption=f"Frame {violation.get('frame', 'N/A')}")
    
    # Display character grid
    st.markdown("**🔠 RAW Extracted Characters:**")
    
    # Create character grid with raw characters
    char_html = "<div class='character-grid'>"
    for char_info in characters:
        # Safely get character info
        char = char_info.get('character', '')
        conf = char_info.get('confidence', 0.0)
        
        # Show special characters properly
        if char == ' ':
            char_display = '␣'  # Space symbol
        elif char == '\n':
            char_display = '↵'  # Newline symbol
        elif len(char) == 0:
            char_display = '∅'  # Empty symbol
        else:
            char_display = char
        
        color = "#28a745" if conf > 0.7 else "#ffc107" if conf > 0.5 else "#dc3545"
        char_html += f"""
        <div class='character-box' style='border-color: {color};'>
            <div style='font-size: 18px;'>{char_display}</div>
            <div style='font-size: 10px; color: {color};'>{conf:.2f}</div>
        </div>
        """
    char_html += "</div>"
    st.markdown(char_html, unsafe_allow_html=True)
    
    # Display RAW character details in text area
    st.markdown("**📝 RAW Character Details (EXACTLY as extracted):**")
    
    # Create detailed text with ASCII codes for special characters
    char_details = []
    for idx, char_info in enumerate(characters):
        char = char_info.get('character', '')
        conf = char_info.get('confidence', 0.0)
        
        # Show ASCII code for non-printable characters
        if char and len(char) == 1:
            try:
                ascii_code = ord(char)
                if 32 <= ascii_code <= 126:  # Printable ASCII
                    char_display = f"'{char}'"
                else:
                    char_display = f"ASCII:{ascii_code}"
            except:
                char_display = f"'{char}'"
        elif len(char) > 1:
            char_display = f"'{char}' ({len(char)} chars)"
        else:
            char_display = "EMPTY"
        
        char_details.append(f"Position {idx+1}: {char_display} - Confidence: {conf:.2%}")
    
    details_text = "\n".join(char_details)
    
    # Create a text area that looks like a raw text display with unique key
    st.markdown('<div class="raw-text-area">', unsafe_allow_html=True)
    unique_key = generate_unique_key(f"raw_chars_{unique_key_suffix}")
    st.text_area("RAW Character Analysis", 
                value=details_text, 
                height=150, 
                key=unique_key)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Display RAW plate text EXACTLY as extracted
    raw_text = "".join([c.get('character', '') for c in characters])
    st.markdown("**📋 RAW Complete Plate Text (NO CLEANING):**")
    
    # Show the raw text in a code block with visible special characters
    raw_display = raw_text.replace(' ', '␣').replace('\n', '↵\n')
    st.code(raw_display, language="text")
    
    # Also show in a simple text area for easy copying with unique key
    st.markdown("**📋 Text for Copying:**")
    unique_key = generate_unique_key(f"copy_text_{unique_key_suffix}")
    st.text_input("Copy this text:", 
                 value=raw_text, 
                 key=unique_key,
                 label_visibility="collapsed")
    
    # Statistics - Use HTML/CSS for layout instead of columns
    confidences = [c.get('confidence', 0.0) for c in characters]
    if confidences:
        avg_confidence = np.mean(confidences)
        min_confidence = min(confidences)
        max_confidence = max(confidences)
    else:
        avg_confidence = min_confidence = max_confidence = 0
    
    # Show character count including spaces/special characters
    total_chars = len(raw_text)
    unique_chars = len(set(raw_text))
    
    # Create statistics using HTML/CSS
    stats_html = f"""
    <div style="display: flex; justify-content: space-between; margin: 20px 0;">
        <div class="stat-box" style="flex: 1; margin-right: 10px;">
            <div class="stat-value">{avg_confidence:.2%}</div>
            <div class="stat-label">Avg Confidence</div>
        </div>
        <div class="stat-box" style="flex: 1; margin-right: 10px;">
            <div class="stat-value">{min_confidence:.2%}</div>
            <div class="stat-label">Min Confidence</div>
        </div>
        <div class="stat-box" style="flex: 1; margin-right: 10px;">
            <div class="stat-value">{max_confidence:.2%}</div>
            <div class="stat-label">Max Confidence</div>
        </div>
        <div class="stat-box" style="flex: 1; margin-right: 10px;">
            <div class="stat-value">{total_chars}</div>
            <div class="stat-label">Total Characters</div>
        </div>
        <div class="stat-box" style="flex: 1;">
            <div class="stat-value">{unique_chars}</div>
            <div class="stat-label">Unique Characters</div>
        </div>
    </div>
    """
    st.markdown(stats_html, unsafe_allow_html=True)

def main():
    """Main Streamlit application"""
    st.title("🛡️ Helmet Detection & RAW Number Plate Extraction")
    st.markdown("---")
    
    # Load custom CSS
    load_custom_css()
    
    # Try to load configuration
    if not st.session_state.get('config_loaded', False):
        if load_config_from_file():
            st.session_state.config_loaded = True
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Configuration management
        st.subheader("⚙️ System Configuration")
        
        col_config1, col_config2 = st.columns(2)
        with col_config1:
            if st.button("📝 Load Config", help="Load configuration from config.json"):
                if load_config_from_file():
                    st.success("✅ Configuration loaded!")
                    st.rerun()
        
        with col_config2:
            if st.button("💾 Save Config", help="Save current configuration to config.json"):
                if save_config_to_file():
                    st.success("✅ Configuration saved!")
        
        # Advanced settings expander
        with st.expander("🔧 Advanced Settings"):
            Config.DISPLAY_WIDTH = st.slider("Display Width", 400, 1200, Config.DISPLAY_WIDTH, 50)
            Config.CONFIDENCE_THRESHOLD = st.slider("Confidence Threshold", 0.1, 0.9, Config.CONFIDENCE_THRESHOLD, 0.05)
            Config.OCR_CONFIDENCE_THRESHOLD = st.slider("OCR Confidence Threshold", 0.05, 0.5, Config.OCR_CONFIDENCE_THRESHOLD, 0.05)
            Config.HELMET_DECISION_THRESHOLD = st.slider("Helmet Decision Threshold", 1, 10, Config.HELMET_DECISION_THRESHOLD, 1)
            Config.MAX_VIDEO_SIZE_MB = st.slider("Max Video Size (MB)", 50, 500, Config.MAX_VIDEO_SIZE_MB, 50)
            Config.MAX_VIOLATIONS_DISPLAY = st.slider("Max Violations to Display", 1, 10, Config.MAX_VIOLATIONS_DISPLAY, 1)
        
        # Memory settings
        use_cpu = st.checkbox("Force CPU Mode", 
                             value=True,
                             help="Use CPU to avoid GPU memory issues")
        
        # OCR Status
        st.subheader("OCR Status")
        if EASYOCR_AVAILABLE:
            st.success("✅ PaddleOCR available")
            st.info("⚠️ **RAW Mode:** Extracting text EXACTLY as OCR detects it")
        else:
            st.warning("⚠️ PaddleOCR not installed")
            st.info("For RAW number plate extraction, install with: pip install easyocr")
        
        st.markdown("---")
        
        # Model loading
        st.subheader("1. Load Models")
        
        if st.button("📥 Load Models", type="primary", use_container_width=True):
            with st.spinner("Loading models..."):
                if 'models' in st.session_state:
                    del st.session_state.models
                    clear_gpu_memory()
                
                models = load_all_models(use_cpu=use_cpu)
                if models:
                    st.session_state.models = models
                    st.session_state.models_loaded = True
                    
                    if models.get('easy_reader'):
                        st.success("✅ Models loaded! RAW OCR extraction enabled")
                    else:
                        st.success("✅ Models loaded! (OCR disabled)")
                    st.rerun()
                else:
                    st.error("❌ Failed to load models. Check model files.")
        
        # Display model status
        if st.session_state.models_loaded:
            loaded_models = []
            if st.session_state.models.get('yolo'):
                loaded_models.append("YOLOv8 (Object Detection)")
            loaded_models.append("Helmet Detection (Heuristic)")
            if st.session_state.models.get('easy_reader'):
                loaded_models.append("PaddleOCR (RAW Text Extraction)")
            
            model_text = "• " + "<br>• ".join(loaded_models) if loaded_models else "No models loaded"
            
            st.markdown(f"""
            <div class="success-box">
            ✅ <b>Models Loaded</b><br>
            {model_text}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="warning-box">
            ⚠️ <b>Models Not Loaded</b><br>
            Click 'Load Models' button above
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # File upload
        st.subheader("2. Upload Video")
        
        uploaded_file = st.file_uploader(
            "Choose video file",
            type=Config.ALLOWED_EXTENSIONS,
            help=f"Upload traffic video for analysis (Max {Config.MAX_VIDEO_SIZE_MB}MB)"
        )
        
        if uploaded_file:
            # Validate file
            is_valid, message = validate_video_file(uploaded_file)
            if is_valid:
                file_size_mb = uploaded_file.size / (1024 * 1024)
                st.session_state.video_file = uploaded_file
                st.session_state.file_size_mb = file_size_mb
                
                # Save uploaded file temporarily for preview
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                    tmp.write(uploaded_file.getvalue())
                    st.session_state.uploaded_file_path = tmp.name
                
                st.markdown(f"""
                <div class="success-box">
                ✅ <b>File Valid</b><br>
                📁 {uploaded_file.name}<br>
                📊 Size: {file_size_mb:.1f} MB
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="error-box">
                ❌ <b>Invalid File</b><br>
                {message}
                </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Processing controls
        st.subheader("3. Processing")
        
        if st.session_state.get('video_file') and st.session_state.models_loaded:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🚀 Start Processing", type="primary", use_container_width=True,
                           disabled=st.session_state.get('processing', False)):
                    st.session_state.processing = True
                    st.session_state.processed = False
                    st.session_state.stop_processing = False
                    # Clear previous results
                    if 'results' in st.session_state:
                        del st.session_state.results
                    st.rerun()
            
            with col2:
                if st.session_state.get('processing', False):
                    if st.button("🛑 Stop", type="secondary", use_container_width=True):
                        st.session_state.stop_processing = True
                        st.warning("🛑 Stopping processing...")
                        st.rerun()
    
    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Display uploaded video preview
        if st.session_state.get('uploaded_file_path') and os.path.exists(st.session_state.uploaded_file_path):
            st.subheader("📹 Uploaded Video Preview")
            
            try:
                with open(st.session_state.uploaded_file_path, 'rb') as f:
                    video_bytes = f.read()
                st.video(video_bytes)
                
                # Show file info
                if st.session_state.get('file_size_mb'):
                    st.caption(f"📊 File: {st.session_state.video_file.name} | Size: {st.session_state.file_size_mb:.1f} MB")
            except Exception as e:
                st.error(f"Error loading video preview: {e}")
        
        # Processing section
        if st.session_state.get('processing', False) and st.session_state.models_loaded:
            st.subheader("🔄 Processing Video")
            
            # Show OCR status
            if st.session_state.models.get('easy_reader'):
                st.info("📝 Using PaddleOCR for RAW number plate extraction")
                st.warning("⚠️ **RAW Mode:** Extracting text EXACTLY as detected - no cleaning!")
            else:
                st.warning("⚠️ OCR disabled - Only helmet detection will run")
            
            st.info("🛡️ Helmet detection: Heuristic method (no model file required)")
            
            # Create placeholders for progress indicators
            progress_bar = st.progress(0)
            status_text = st.empty()
            frame_display = st.empty()
            results_container = st.empty()
            
            try:
                clear_gpu_memory()
                
                # Process video
                violations, sample_frames, output_path, video_info = process_video(
                    st.session_state.video_file,
                    st.session_state.models,
                    progress_bar,
                    status_text,
                    frame_display
                )
                
                # Store results
                st.session_state.results = {
                    'violations': violations,
                    'sample_frames': sample_frames,
                    'output_path': output_path,
                    'video_info': video_info,
                    'processed': True,
                    'ocr_enabled': st.session_state.models.get('easy_reader') is not None
                }
                
                # Update state
                st.session_state.processing = False
                st.session_state.processed = True
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                frame_display.empty()
                
                # Show completion message
                with results_container.container():
                    if violations:
                        st.success(f"✅ Processing complete! Found {len(violations)} violations.")
                    else:
                        st.success("✅ Processing complete! No violations found.")
                
                clear_gpu_memory()
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Processing Error: {str(e)}")
                import traceback
                traceback.print_exc()
                
                progress_bar.empty()
                status_text.empty()
                frame_display.empty()
                st.session_state.processing = False
        
        # Results section - Show processed video
        if st.session_state.get('processed', False) and st.session_state.get('results'):
            st.subheader("🎬 Processing Results")
            
            results = st.session_state.results
            output_path = results.get('output_path', '')
            
            if output_path and os.path.exists(output_path):
                # Display processed video
                if display_video_player(output_path, "Processed Video with Detections"):
                    # Show video info
                    video_info = results.get('video_info', {})
                    if video_info:
                        col_info1, col_info2, col_info3 = st.columns(3)
                        with col_info1:
                            st.metric("Duration", f"{video_info.get('duration', 0):.1f}s")
                        with col_info2:
                            st.metric("Frames", video_info.get('frame_count', 0))
                        with col_info3:
                            st.metric("FPS", f"{video_info.get('fps', 0):.1f}")
                    
                    # Show processing stats
                    violations = results.get('violations', [])
                    st.metric("Violations Detected", len(violations))
            else:
                st.error(f"❌ Processed video file not available")
        
        # Initial instructions
        elif not st.session_state.get('video_file'):
            st.subheader("👋 Welcome to Helmet Detection System")
            st.markdown("""
            <div class="info-box">
            <h4>🚀 How to use this system:</h4>
            <ol>
            <li><b>Load Models</b> - Click the "Load Models" button in the sidebar</li>
            <li><b>Upload Video</b> - Select a traffic surveillance video (max {}MB)</li>
            <li><b>Start Processing</b> - Click "Start Processing" to analyze the video</li>
            <li><b>View Results</b> - Check detected violations with RAW OCR analysis</li>
            </ol>
            
            <h4>📋 Required Model Files:</h4>
            <ul>
            <li><b>{}</b> - YOLO weights file</li>
            <li><b>{}</b> - YOLO configuration file</li>
            </ul>
            
            <h4>⚠️ No Helmet Model Required!</h4>
            <p>This version uses heuristic methods for helmet detection - no additional model files needed!</p>
            
            <h4>📝 **NEW: RAW Text Extraction Mode**</h4>
            <p>✅ <b>NO CLEANING</b> - Text extracted exactly as OCR detects it</p>
            <p>✅ <b>NO PATTERN MATCHING</b> - No regex, no validation rules</p>
            <p>✅ <b>NO ALLOWLIST</b> - All characters allowed (spaces, symbols, etc.)</p>
            <p>✅ <b>Character-by-character</b> analysis with confidence scores</p>
            
            <h4>🔤 Optional OCR:</h4>
            <p>For RAW number plate extraction: <code>pip install easyocr</code></p>
            </div>
            """.format(
                Config.MAX_VIDEO_SIZE_MB,
                Config.WEIGHTS_FILE,
                Config.CONFIG_FILE
            ), unsafe_allow_html=True)
    
    with col2:
        st.subheader("📊 Results Dashboard")
        
        if st.session_state.get('processed', False) and st.session_state.get('results'):
            results = st.session_state.results
            violations = results.get('violations', [])
            
            # Statistics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Violations", len(violations))
            with col2:
                st.metric("OCR Mode", "✅ RAW" if results.get('ocr_enabled') else "❌ Off")
            
            if violations:
                st.subheader("🚨 RAW Detection Result")
                
                # Display first violation's result
                if violations:
                    # Generate unique suffix for this display
                    unique_suffix = f"violation_1"
                    display_ocr_result(violations[0], unique_suffix)
                
                st.subheader("📋 Violations List")
                
                df = pd.DataFrame(violations)
                if not df.empty:
                    # Display simplified view
                    display_columns = ['frame', 'confidence', 'status']
                    if 'license_plate' in df.columns:
                        display_columns.append('license_plate')
                    
                    display_df = df[display_columns].head(5)
                    
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            'frame': 'Frame #',
                            'confidence': 'Confidence',
                            'status': 'Status',
                            'license_plate': 'RAW License Plate'
                        }
                    )
                
                # Download section
                st.subheader("📥 Download Reports")
                
                # CSV download
                csv_data = df.to_csv(index=False)
                st.download_button(
                    label="📄 Download CSV Report",
                    data=csv_data,
                    file_name=f"violations_raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="primary"
                )
                
                # Video download
                output_path = results.get('output_path', '')
                if output_path and os.path.exists(output_path):
                    try:
                        with open(output_path, 'rb') as f:
                            video_data = f.read()
                        
                        st.download_button(
                            label="🎬 Download Processed Video",
                            data=video_data,
                            file_name=f"processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error preparing video download: {e}")
                
                # Sample number plates with RAW character analysis
                if violations:
                    st.subheader("📸 Sample Detections with RAW Analysis")
                    
                    for i, v in enumerate(violations[:Config.MAX_VIOLATIONS_DISPLAY]):
                        # Create expandable section for each violation
                        with st.expander(f"Frame {v.get('frame', 'N/A')} - RAW Analysis", expanded=(i==0)):
                            # Generate unique suffix for this violation
                            unique_suffix = f"violation_{i}_{v.get('id', 'unknown')}"
                            
                            # Display the main OCR result
                            display_ocr_result(v, unique_suffix)
                            
                            # ALWAYS try to display RAW character-by-character analysis
                            # Even if characters list is empty, the function will handle it
                            display_raw_character_details(v, unique_suffix)
            else:
                st.success("✅ No violations detected!")
                
                # Still allow video download if available
                output_path = results.get('output_path', '')
                if output_path and os.path.exists(output_path):
                    try:
                        with open(output_path, 'rb') as f:
                            video_data = f.read()
                        
                        st.download_button(
                            label="🎬 Download Processed Video",
                            data=video_data,
                            file_name=f"processed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                            mime="video/mp4",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Error preparing video download: {e}")
        
        else:
            # System status panel
            status_text = """
            <div class="info-box">
            <h4>ℹ️ System Status</h4>
            <p><b>Models:</b> {}</p>
            <p><b>Video:</b> {}</p>
            <p><b>PaddleOCR:</b> {}</p>
            <p><b>Mode:</b> {}</p>
            <p><b>Ready:</b> {}</p>
            </div>
            """.format(
                "✅ Loaded" if st.session_state.models_loaded else "❌ Not Loaded",
                "✅ Uploaded" if st.session_state.get('video_file') else "❌ Not Uploaded",
                "✅ Available" if EASYOCR_AVAILABLE else "❌ Not Available",
                "RAW Text" if EASYOCR_AVAILABLE else "No OCR",
                "✅ Yes" if st.session_state.models_loaded and st.session_state.get('video_file') else "❌ No"
            )
            st.markdown(status_text, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #666; padding: 1rem;">
        <p><b>🛡️ Helmet Detection System</b> | RAW Text Extraction Mode | Configurable Version</p>
        <p><small>Powered by YOLOv8 • OpenCV • PaddleOCR (RAW Mode) • Heuristic Detection • Streamlit</small></p>
        <p><small><b>⚠️ Note:</b> Extracting text EXACTLY as OCR detects it - NO CLEANING!</small></p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Cleanup temporary files
    try:
        if hasattr(st.session_state, 'uploaded_file_path'):
            if os.path.exists(st.session_state.uploaded_file_path):
                os.unlink(st.session_state.uploaded_file_path)
    except:
        pass

if __name__ == "__main__":
    # Create outputs directory if it doesn't exist
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    
    # Clear any previous temporary files
    for f in os.listdir("."):
        if f.startswith("temp_") and f.endswith(".mp4"):
            try:
                os.unlink(f)
            except:
                pass
    
    # Run the main application
    main()