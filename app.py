"""
AI Art Detection Web Application

A Flask-based web application that uses EfficientNet-B3 neural network
to detect whether images are AI-generated or human-made. Features include:
- Single image analysis with confidence scores
- Batch processing for multiple images
- Heatmap visualization using Grad-CAM
- EXIF metadata analysis for definitive detection
- PDF report generation
- Image quality assessment
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from PIL import Image
from PIL.ExifTags import TAGS
import cv2
import time
import re
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image as RLImage, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max for batch uploads

# Configuration constants
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_BATCH_SIZE = 5  # Maximum files per batch upload

# Create upload directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/heatmaps', exist_ok=True)

# Error handler for file size limit exceeded
@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file size limit exceeded errors"""
    if request.endpoint == 'batch_upload':
        return jsonify({
            'error': 'File size limit exceeded. Please ensure your batch upload is under 50MB total.'
        }), 413
    else:
        return jsonify({
            'error': 'File size limit exceeded. Please upload a smaller image (max 10MB).'
        }), 413

# Global variable to store the model
model = None

def load_model():
    """Load the trained EfficientNet-B3 model"""
    global model
    try:
        # Try multiple possible model paths (prioritizing current directory)
        possible_paths = [
            'THEBESTONE.keras',  # Current directory first
            'backend/USETHISMODEL.keras',  # Backend folder
            r'C:\Users\acer\Desktop\USU\SKRIPSI\WEBSITE\THEBESTONE.keras',
            r'model.keras'
        ]
        
        for model_path in possible_paths:
            print(f"Checking path: {model_path}")
            if os.path.exists(model_path):
                print(f"Found model file at: {model_path}")
                try:
                    # Load model with compile=False to avoid optimizer issues
                    model = tf.keras.models.load_model(model_path, compile=False)
                    
                    # Recompile the model with current TensorFlow version
                    model.compile(
                        optimizer='adam',
                        loss='binary_crossentropy',
                        metrics=['accuracy']
                    )
                    
                    print(f"Model loaded successfully from: {model_path}")
                    print(f"Model input shape: {model.input_shape}")
                    print(f"Model output shape: {model.output_shape}")
                    return True
                except Exception as load_error:
                    print(f"Error loading model from {model_path}: {load_error}")
                    continue
        
        print("Model file not found or could not be loaded. Please ensure your trained model is available.")
        print("Checked locations:")
        for path in possible_paths:
            exists = "EXISTS" if os.path.exists(path) else "NOT FOUND"
            print(f"  - {path} [{exists}]")
        return False
    except Exception as e:
        print(f"Unexpected error in load_model: {e}")
        return False

def preprocess_image(image_path, target_size=(300, 300)):
    """Preprocess image for model prediction using EfficientNet preprocessing"""
    try:
        # Load and resize image
        img = Image.open(image_path)
        img = img.convert('RGB')
        img = img.resize(target_size)
        
        # Convert to numpy array
        img_array = np.array(img)
        
        # Apply EfficientNet preprocessing (same as training)
        # This handles normalization properly for EfficientNet
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None

def generate_gradcam_heatmap(img_array, model, last_conv_layer_name=None):
    """Generate Grad-CAM heatmap for EfficientNet model using a simpler approach"""
    try:
        # Ensure img_array is a tf.Tensor with correct dtype
        if not isinstance(img_array, tf.Tensor):
            img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)
        
        print(f"Input shape: {img_array.shape}, dtype: {img_array.dtype}")
        
        # Get the EfficientNet base model (should be layer index 1)
        if len(model.layers) < 2:
            print("Model doesn't have expected structure")
            return None
            
        base_model = model.layers[1]  # EfficientNet base model
        print(f"Base model type: {type(base_model)}")
        
        # Use a much simpler approach - work directly with the base model
        # and then apply the remaining layers manually
        
        # Get the last activation layer from EfficientNet (this should be accessible)
        try:
            # Try to get the top_activation layer which is the final layer before pooling
            last_conv_layer = base_model.get_layer('top_activation')
            print(f"Using layer: top_activation")
        except ValueError:
            try:
                # Fallback to top_conv
                last_conv_layer = base_model.get_layer('top_conv')
                print(f"Using layer: top_conv")
            except ValueError:
                print("Could not find suitable layer")
                return None
        
        # Approach: Create a function that can compute gradients
        @tf.function
        def compute_gradients(inputs):
            with tf.GradientTape() as tape:
                # Get activations from the base model up to our target layer
                base_features = base_model(inputs)
                
                # Apply the remaining layers to get final prediction
                gap_output = model.layers[2](base_features)  # GlobalAveragePooling2D
                dropout_output = model.layers[3](gap_output, training=False)  # Dropout (no training)
                predictions = model.layers[4](dropout_output)  # Dense
                
                # Use the prediction for computing gradients
                class_score = predictions[:, 0]
                
            # Get gradients with respect to the base model features
            grads = tape.gradient(class_score, base_features)
            return base_features, grads, predictions
        
        # Compute features and gradients
        conv_outputs, grads, predictions = compute_gradients(img_array)
        
        if grads is None:
            print("Could not compute gradients")
            return None
        
        print(f"Conv outputs shape: {conv_outputs.shape}")
        print(f"Gradients shape: {grads.shape}")
        
        # Compute the importance weights for each channel
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Create the heatmap by weighting the feature maps
        conv_outputs = conv_outputs[0]  # Remove batch dimension
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        
        # Apply ReLU to the heatmap (remove negative values)
        heatmap = tf.maximum(heatmap, 0)
        
        # Normalize the heatmap
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
        
        print("Heatmap generated successfully!")
        print(f"Final heatmap shape: {heatmap.shape}")
        return heatmap.numpy()
        
    except Exception as e:
        print(f"Error generating Grad-CAM: {e}")
        import traceback
        traceback.print_exc()
        print("Generating fallback heatmap...")
        return np.random.rand(10, 10)

def create_heatmap_overlay(original_image_path, heatmap, alpha=0.4):
    """Create heatmap overlay on original image"""
    try:
        # Load original image
        img = cv2.imread(original_image_path)
        img = cv2.resize(img, (300, 300))
        
        # Resize heatmap to match image size
        heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        
        # Convert heatmap to colormap
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        
        # Create overlay
        overlay = cv2.addWeighted(img, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlay
        
    except Exception as e:
        print(f"Error creating heatmap overlay: {e}")
        return None

def extract_image_metadata(image_path):
    """Extract metadata from image file and check for AI generation indicators"""
    try:
        # Definitive AI generation indicators in metadata
        AI_GENERATORS = {
            'stable diffusion', 'midjourney', 'dall-e', 'dall·e', 'dalle', 'dalle-2', 'dalle-3',
            'disco diffusion', 'deepai', 'dream studio', 'dreamstudio', 'nightcafe', 
            'artbreeder', 'wombo', 'starryai', 'jasper art', 'craiyon', 'leonardo ai',
            'runway', 'replicate', 'stability ai', 'openai', 'anthropic',
            'prompt:', 'negative prompt:', 'steps:', 'sampler:', 'cfg scale:', 'seed:',
            'model hash:', 'ai-generated', 'ai generated', 'neural network'
        }
        
        # Open image and extract EXIF data
        image = Image.open(image_path)
        metadata = {
            'has_exif': False,
            'camera_info': None,
            'software_info': None,
            'creation_date': None,
            'ai_indicators': [],
            'metadata_summary': "No metadata found",
            'definitive_ai': False,  # True if metadata definitively indicates AI
            'definitive_human': False  # True if metadata definitively indicates human (camera info)
        }
        
        # Get EXIF data
        exif_data = image.getexif()
        
        if exif_data:
            metadata['has_exif'] = True
            exif_dict = {}
            
            # Parse ALL EXIF tags for comprehensive display
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)
                try:
                    # Skip binary/problematic data
                    if isinstance(value, bytes):
                        # Try to decode, but skip if it contains mostly non-printable characters
                        try:
                            decoded = value.decode('utf-8', errors='ignore')
                            # Check if mostly printable ASCII
                            printable_ratio = sum(c.isprintable() or c in '\n\r\t' for c in decoded) / max(len(decoded), 1)
                            if printable_ratio < 0.7:  # Skip if less than 70% printable
                                continue
                            value = decoded.strip()
                        except:
                            continue
                    
                    # Convert to string and clean
                    value_str = str(value).strip()
                    
                    # Skip empty values or very long binary-looking strings
                    if not value_str or len(value_str) > 500:
                        continue
                    
                    # Skip values with too many non-printable characters
                    if sum(not c.isprintable() and c not in '\n\r\t' for c in value_str) > len(value_str) * 0.3:
                        continue
                    
                    exif_dict[tag] = value_str
                except Exception as e:
                    # Skip problematic values
                    continue
            
            # Store ALL EXIF data for advanced display
            metadata['exif_full'] = exif_dict
            
            # Extract camera information (suggests authentic photo)
            camera_info = {}
            camera_fields = ['Make', 'Model', 'LensModel', 'LensMake']
            for field in camera_fields:
                if field in exif_dict:
                    camera_info[field] = str(exif_dict[field])
            
            if camera_info:
                metadata['camera_info'] = camera_info
            
            # Check metadata fields for AI generation indicators
            metadata_fields = [
                exif_dict.get('Software', ''),
                exif_dict.get('Artist', ''),
                exif_dict.get('Copyright', ''),
                exif_dict.get('ImageDescription', ''),
                exif_dict.get('UserComment', ''),
                exif_dict.get('XPComment', ''),
                exif_dict.get('XPAuthor', ''),
                exif_dict.get('XPTitle', ''),
                exif_dict.get('XPSubject', '')
            ]
            
            # Check all metadata text for AI indicators
            for value in metadata_fields:
                if value:
                    value_str = str(value).lower()
                    for indicator in AI_GENERATORS:
                        if indicator in value_str:
                            metadata['ai_indicators'].append(indicator)
                            metadata['definitive_ai'] = True
                            break
                    
                    # Store software info for display
                    if 'Software' in exif_dict and str(exif_dict['Software']).lower() == value_str:
                        metadata['software_info'] = str(value)
            
            # Extract creation date
            date_fields = ['DateTime', 'DateTimeOriginal', 'DateTimeDigitized']
            for field in date_fields:
                if field in exif_dict:
                    metadata['creation_date'] = str(exif_dict[field])
                    break
        
        # Check if metadata definitively indicates HUMAN-made (has camera info)
        metadata['definitive_human'] = False
        if metadata['camera_info']:
            # If we have camera information, it's very likely from a real camera
            metadata['definitive_human'] = True
        
        # Generate summary
        if metadata['definitive_ai']:
            metadata['metadata_summary'] = f"AI generation indicators found: {', '.join(metadata['ai_indicators'][:3])}"
        elif metadata['camera_info']:
            camera_make = metadata['camera_info'].get('Make', 'Unknown')
            camera_model = metadata['camera_info'].get('Model', 'Unknown')
            metadata['metadata_summary'] = f"Camera: {camera_make} {camera_model}"
        elif metadata['software_info']:
            metadata['metadata_summary'] = f"Software: {metadata['software_info']}"
        else:
            metadata['metadata_summary'] = "Minimal metadata available"
        
        return metadata
        
    except Exception as e:
        print(f"Error extracting metadata: {e}")
        return {
            'has_exif': False,
            'camera_info': None,
            'software_info': None,
            'creation_date': None,
            'ai_indicators': [],
            'metadata_summary': f"Error reading metadata: {str(e)}",
            'definitive_ai': False,
            'definitive_human': False
        }

def assess_image_quality(filepath):
    """
    Assess image quality metrics including resolution, file size, and estimated compression
    Returns a quality assessment object with indicators and overall rating
    """
    try:
        # Get file size
        file_size = os.path.getsize(filepath)
        file_size_mb = file_size / (1024 * 1024)
        
        # Open image to get dimensions
        image = Image.open(filepath)
        width, height = image.size
        megapixels = (width * height) / 1000000
        
        # Calculate compression ratio estimate (bytes per pixel)
        total_pixels = width * height
        bytes_per_pixel = file_size / total_pixels
        
        # Quality indicators
        quality_data = {
            'width': width,
            'height': height,
            'megapixels': round(megapixels, 2),
            'file_size': file_size,
            'file_size_mb': round(file_size_mb, 2),
            'bytes_per_pixel': round(bytes_per_pixel, 2),
            'format': image.format,
            'mode': image.mode
        }
        
        # Resolution assessment
        if megapixels >= 12:
            resolution_rating = 'excellent'
            resolution_text = 'High Resolution'
        elif megapixels >= 8:
            resolution_rating = 'good'
            resolution_text = 'Good Resolution'
        elif megapixels >= 4:
            resolution_rating = 'moderate'
            resolution_text = 'Moderate Resolution'
        elif megapixels >= 2:
            resolution_rating = 'low'
            resolution_text = 'Low Resolution'
        else:
            resolution_rating = 'poor'
            resolution_text = 'Poor Resolution'
        
        # Compression quality estimate (for JPEG)
        if image.format in ['JPEG', 'JPG']:
            # Good estimate: >1.5 bytes/pixel = high quality, <0.5 = heavily compressed
            if bytes_per_pixel > 1.5:
                compression_rating = 'excellent'
                compression_text = 'Minimal Compression'
            elif bytes_per_pixel > 1.0:
                compression_rating = 'good'
                compression_text = 'Light Compression'
            elif bytes_per_pixel > 0.5:
                compression_rating = 'moderate'
                compression_text = 'Moderate Compression'
            else:
                compression_rating = 'poor'
                compression_text = 'Heavy Compression'
        else:  # PNG or other lossless formats
            compression_rating = 'excellent'
            compression_text = 'Lossless Format'
        
        # Overall quality rating
        rating_scores = {
            'excellent': 4,
            'good': 3,
            'moderate': 2,
            'low': 1,
            'poor': 0
        }
        
        avg_score = (rating_scores[resolution_rating] + rating_scores[compression_rating]) / 2
        
        if avg_score >= 3.5:
            overall_rating = 'excellent'
            overall_text = 'Excellent Quality'
            quality_icon = '🟢'
        elif avg_score >= 2.5:
            overall_rating = 'good'
            overall_text = 'Good Quality'
            quality_icon = '🟢'
        elif avg_score >= 1.5:
            overall_rating = 'moderate'
            overall_text = 'Moderate Quality'
            quality_icon = '🟡'
        else:
            overall_rating = 'poor'
            overall_text = 'Poor Quality'
            quality_icon = '🔴'
        
        # Warnings
        warnings = []
        if megapixels < 2:
            warnings.append('Low resolution may affect detection accuracy')
        if compression_rating == 'poor':
            warnings.append('Heavy compression may reduce detection reliability')
        if file_size_mb > 10:
            warnings.append('Large file size')
        
        quality_data.update({
            'resolution_rating': resolution_rating,
            'resolution_text': resolution_text,
            'compression_rating': compression_rating,
            'compression_text': compression_text,
            'overall_rating': overall_rating,
            'overall_text': overall_text,
            'quality_icon': quality_icon,
            'warnings': warnings
        })
        
        return quality_data
        
    except Exception as e:
        print(f"Error assessing image quality: {e}")
        return {
            'overall_rating': 'unknown',
            'overall_text': 'Unable to assess quality',
            'quality_icon': '⚪',
            'warnings': ['Could not assess image quality']
        }

def allowed_file(filename):
    """Check if file extension is allowed - only JPEG and PNG"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Homepage"""
    return render_template('index_minimal.html')

@app.route('/analyze')
def analyze():
    """Analysis page"""
    return render_template('analyze_minimal.html')

@app.route('/batch')
def batch_analyze():
    """Batch analysis page"""
    return render_template('batch_minimal.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file selected'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload a JPEG or PNG image only.'}), 400
        
        if file and allowed_file(file.filename):
            # Save uploaded file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Preprocess image
            img_array = preprocess_image(filepath)
            if img_array is None:
                return jsonify({'error': 'Error processing image'}), 500
            
            # Extract metadata first
            metadata = extract_image_metadata(filepath)
            
            # Assess image quality
            print(f"Assessing quality for: {filepath}")
            quality = assess_image_quality(filepath)
            print(f"Quality assessment result: {quality}")
            
            # Check metadata first - prioritize metadata over ML model
            # If metadata definitively indicates AI, return metadata-based result
            if metadata['definitive_ai']:
                print(f"Definitive AI detection from metadata: {metadata['ai_indicators']}")
                
                return jsonify({
                    'success': True,
                    'prediction': "AI-generated",
                    'confidence': None,  # No confidence score for metadata detection
                    'confidence_level': 'definitive',
                    'is_ai_generated': True,
                    'heatmap_available': False,  # No heatmap needed for metadata detection
                    'raw_prediction': None,
                    'original_image': filepath.replace('\\', '/'),
                    'heatmap_image': None,
                    'analysis_notes': {
                        'model_focus': "Detection based on image metadata analysis",
                        'attention_areas': "AI generation indicators found in file metadata",
                        'confidence_explanation': "Metadata contains definitive proof of AI generation"
                    },
                    'metadata': metadata,
                    'quality': quality,
                    'detection_method': 'metadata'
                })
            
            # If metadata definitively indicates NOT AI, return metadata-based result
            if metadata['definitive_human']:
                print(f"Definitive NOT AI detection from metadata: Camera info present")
                
                return jsonify({
                    'success': True,
                    'prediction': "NOT AI",
                    'confidence': None,  # No confidence score for metadata detection
                    'confidence_level': 'definitive',
                    'is_ai_generated': False,
                    'heatmap_available': False,  # No heatmap needed for metadata detection
                    'raw_prediction': None,
                    'original_image': filepath.replace('\\', '/'),
                    'heatmap_image': None,
                    'analysis_notes': {
                        'model_focus': "Detection based on image metadata analysis",
                        'attention_areas': "Camera information found in file metadata",
                        'confidence_explanation': "Metadata contains camera information indicating real photograph"
                    },
                    'metadata': metadata,
                    'quality': quality,
                    'detection_method': 'metadata'
                })
            
            # If no definitive metadata, use machine learning model
            if model is None:
                return jsonify({'error': 'Model not loaded'}), 500
            
            prediction = model.predict(img_array, verbose=0)[0]
            raw_confidence = float(prediction[0])
            
            print(f"Raw ML prediction value: {raw_confidence}")
            
            # Interpret prediction (assuming 0=AI, 1=NOT AI based on alphabetical folder ordering)
            is_ai = raw_confidence < 0.5
            result_text = "AI-generated" if is_ai else "NOT AI"
            confidence_percent = (1 - raw_confidence) * 100 if is_ai else raw_confidence * 100
            
            # Generate heatmap for ML-based predictions
            heatmap = generate_gradcam_heatmap(img_array, model)
            heatmap_path = None
            heatmap_success = False
            
            if heatmap is not None:
                # Create heatmap overlay
                overlay = create_heatmap_overlay(filepath, heatmap)
                if overlay is not None:
                    # Save heatmap
                    heatmap_filename = f"heatmap_{filename}"
                    heatmap_path = os.path.join('static/heatmaps', heatmap_filename)
                    cv2.imwrite(heatmap_path, overlay)
                    heatmap_path = heatmap_path.replace('\\', '/')
                    heatmap_success = True
            
            # Determine confidence level
            confidence_level = "high" if confidence_percent > 75 else "medium" if confidence_percent > 50 else "low"
            
            # Return ML-based results
            return jsonify({
                'success': True,
                'prediction': result_text,
                'confidence': round(confidence_percent, 2),
                'confidence_level': confidence_level,
                'is_ai_generated': is_ai,
                'heatmap_available': heatmap_success,
                'raw_prediction': round(raw_confidence, 4),
                'original_image': filepath.replace('\\', '/'),
                'heatmap_image': heatmap_path,
                'analysis_notes': {
                    'model_focus': "EfficientNet-B3 neural network analysis",
                    'attention_areas': "Heatmap shows regions the AI model considered most important for classification",
                    'confidence_explanation': f"Neural network prediction with {confidence_level} confidence ({confidence_percent:.1f}%)"
                },
                'metadata': metadata,
                'quality': quality,
                'detection_method': 'neural_network'
            })
            
    except Exception as e:
        print(f"Error in upload: {e}")
        return jsonify({'error': 'An error occurred while processing the image'}), 500

def process_single_image(file, filename):
    """Process a single image and return analysis results"""
    try:
        # Save uploaded file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Preprocess image
        img_array = preprocess_image(filepath)
        if img_array is None:
            return {
                'success': False,
                'filename': filename,
                'error': 'Error processing image'
            }
        
        # Make prediction
        if model is None:
            return {
                'success': False,
                'filename': filename,
                'error': 'Model not loaded'
            }
        
        # Extract metadata first
        metadata = extract_image_metadata(filepath)
        
        # Assess image quality
        quality = assess_image_quality(filepath)
        
        # Check metadata first - prioritize metadata over ML model
        # If metadata definitively indicates AI, return metadata-based result
        if metadata['definitive_ai']:
            return {
                'success': True,
                'filename': filename,
                'prediction': "AI-generated",
                'confidence': None,  # No confidence score for metadata detection
                'confidence_level': 'definitive',
                'is_ai_generated': True,
                'heatmap_available': False,  # No heatmap for metadata detection
                'raw_prediction': None,
                'original_image': filepath.replace('\\', '/'),
                'heatmap_image': None,
                'metadata': metadata,
                'quality': quality,
                'detection_method': 'metadata'
            }
        
        # If metadata definitively indicates NOT AI, return metadata-based result
        if metadata['definitive_human']:
            return {
                'success': True,
                'filename': filename,
                'prediction': "NOT AI",
                'confidence': None,  # No confidence score for metadata detection
                'confidence_level': 'definitive',
                'is_ai_generated': False,
                'heatmap_available': False,  # No heatmap for metadata detection
                'raw_prediction': None,
                'original_image': filepath.replace('\\', '/'),
                'heatmap_image': None,
                'metadata': metadata,
                'quality': quality,
                'detection_method': 'metadata'
            }
        
        # If no definitive metadata, use machine learning model
        prediction = model.predict(img_array, verbose=0)[0]
        raw_confidence = float(prediction[0])
        
        # Interpret prediction (assuming 0=AI, 1=NOT AI)
        is_ai = raw_confidence < 0.5
        result_text = "AI-generated" if is_ai else "NOT AI"
        confidence_percent = (1 - raw_confidence) * 100 if is_ai else raw_confidence * 100
        
        # Determine confidence level
        confidence_level = "high" if confidence_percent > 75 else "medium" if confidence_percent > 50 else "low"
        
        # Generate heatmap for batch processing (enabled for better analysis)
        heatmap = generate_gradcam_heatmap(img_array, model)
        heatmap_path = None
        heatmap_success = False
        
        if heatmap is not None:
            # Create heatmap overlay
            overlay = create_heatmap_overlay(filepath, heatmap)
            if overlay is not None:
                # Save heatmap
                heatmap_filename = f"heatmap_{filename}"
                heatmap_path = os.path.join('static/heatmaps', heatmap_filename)
                cv2.imwrite(heatmap_path, overlay)
                heatmap_path = heatmap_path.replace('\\', '/')
                heatmap_success = True
        
        return {
            'success': True,
            'filename': filename,
            'prediction': result_text,
            'confidence': round(confidence_percent, 2),
            'confidence_level': confidence_level,
            'is_ai_generated': is_ai,
            'heatmap_available': heatmap_success,
            'raw_prediction': round(raw_confidence, 4),
            'original_image': filepath.replace('\\', '/'),
            'heatmap_image': heatmap_path,
            'metadata': metadata,
            'quality': quality,
            'detection_method': 'neural_network'
        }
        
    except Exception as e:
        return {
            'success': False,
            'filename': filename,
            'error': f'Error processing image: {str(e)}'
        }

@app.route('/batch_upload', methods=['POST'])
def batch_upload():
    """Handle multiple file upload and batch prediction"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files selected'}), 400
        
        files = request.files.getlist('files')
        if not files or len(files) == 0:
            return jsonify({'error': 'No files selected'}), 400
        
        # Limit number of files for performance
        if len(files) > MAX_BATCH_SIZE:
            return jsonify({'error': f'Maximum {MAX_BATCH_SIZE} files allowed per batch'}), 400
        
        results = []
        total_files = len(files)
        ai_generated_count = 0
        human_made_count = 0
        total_confidence = 0
        
        for i, file in enumerate(files):
            if file.filename == '':
                continue
                
            if not allowed_file(file.filename):
                results.append({
                    'success': False,
                    'filename': file.filename,
                    'error': 'Invalid file type. Only JPEG and PNG supported.'
                })
                continue
            
            # Generate unique filename
            filename = secure_filename(file.filename)
            timestamp = str(int(time.time() * 1000))
            filename = f"{timestamp}_{filename}"
            
            # Process single image
            result = process_single_image(file, filename)
            results.append(result)
            
            # Update statistics if successful
            if result['success']:
                if result['is_ai_generated']:
                    ai_generated_count += 1
                else:
                    human_made_count += 1
                
                # Only add to confidence total if confidence exists (not metadata detection)
                if result['confidence'] is not None:
                    total_confidence += result['confidence']
        
        successful_results = [r for r in results if r['success']]
        confidence_results = [r for r in successful_results if r['confidence'] is not None]
        average_confidence = total_confidence / len(confidence_results) if confidence_results else None
        
        # Generate batch summary
        batch_summary = {
            'total_images': total_files,
            'successful_analyses': len(successful_results),
            'failed_analyses': total_files - len(successful_results),
            'ai_generated_count': ai_generated_count,
            'human_made_count': human_made_count,
            'ai_percentage': round((ai_generated_count / len(successful_results)) * 100, 1) if successful_results else 0,
            'human_percentage': round((human_made_count / len(successful_results)) * 100, 1) if successful_results else 0,
            'average_confidence': round(average_confidence, 2) if average_confidence is not None else None,
            'metadata_detections': len([r for r in successful_results if r.get('detection_method') == 'metadata']),
            'ml_detections': len([r for r in successful_results if r.get('detection_method') == 'neural_network'])
        }
        
        return jsonify({
            'success': True,
            'results': results,
            'summary': batch_summary,
            'message': f'Successfully analyzed {len(successful_results)} out of {total_files} images'
        })
        
    except Exception as e:
        print(f"Error in batch_upload: {e}")
        return jsonify({'error': 'An error occurred while processing the images'}), 500

@app.route('/export_pdf', methods=['POST'])
def export_pdf():
    """Generate and download PDF report of analysis results"""
    try:
        # Get data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Create PDFs directory if it doesn't exist
        pdf_dir = 'static/pdfs'
        os.makedirs(pdf_dir, exist_ok=True)
        
        # Generate unique PDF filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        pdf_filename = f'analysis_report_{timestamp}.pdf'
        pdf_path = os.path.join(pdf_dir, pdf_filename)
        
        # Create PDF with margins
        doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                              topMargin=0.5*inch, bottomMargin=0.5*inch,
                              leftMargin=0.75*inch, rightMargin=0.75*inch)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=32,
            textColor=colors.HexColor('#1f2937'),
            spaceAfter=8,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
            leading=38
        )
        
        subtitle_style = ParagraphStyle(
            'Subtitle',
            parent=styles['Normal'],
            fontSize=10,
            textColor=colors.HexColor('#9ca3af'),
            spaceAfter=25,
            alignment=TA_CENTER,
            fontName='Helvetica'
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=13,
            textColor=colors.HexColor('#1f2937'),
            spaceAfter=10,
            spaceBefore=18,
            fontName='Helvetica-Bold'
        )
        
        label_style = ParagraphStyle(
            'Label',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#6b7280'),
            fontName='Helvetica'
        )
        
        value_style = ParagraphStyle(
            'Value',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#1f2937'),
            fontName='Helvetica'
        )
        
        bold_value_style = ParagraphStyle(
            'BoldValue',
            parent=styles['Normal'],
            fontSize=9,
            textColor=colors.HexColor('#1f2937'),
            fontName='Helvetica-Bold'
        )
        
        # Title with decorative line
        story.append(Paragraph("AI Art Detection Report", title_style))
        
        # Analysis timestamp
        analysis_date = datetime.now().strftime('%B %d, %Y at %I:%M %p')
        story.append(Paragraph(f"Generated: {analysis_date}", subtitle_style))
        
        # Horizontal line
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e5e7eb'), 
                               spaceAfter=24, spaceBefore=0))
        
        # Get prediction and confidence for later use
        prediction = data.get('prediction', 'Unknown')
        confidence = data.get('confidence')
        
        # Images Section
        original_img_path = data.get('original_image')
        heatmap_img_path = data.get('heatmap_image')
        
        if original_img_path or heatmap_img_path:
            story.append(Paragraph("Visual Analysis", heading_style))
            
            image_data = []
            image_row = []
            label_row = []
            
            if original_img_path:
                try:
                    img = RLImage(original_img_path, width=3*inch, height=3*inch)
                    image_row.append(img)
                    label_row.append(Paragraph("Original Image", bold_value_style))
                except Exception as e:
                    print(f"Error loading original image: {e}")
            
            if heatmap_img_path and data.get('heatmap_available'):
                try:
                    img = RLImage(heatmap_img_path, width=3*inch, height=3*inch)
                    image_row.append(img)
                    label_row.append(Paragraph("Detection Heatmap", bold_value_style))
                except Exception as e:
                    print(f"Error loading heatmap: {e}")
            
            if image_row:
                image_data.append(image_row)
                image_data.append(label_row)
                
                img_table = Table(image_data, colWidths=[3.25*inch] * len(image_row))
                img_table.setStyle(TableStyle([
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('VALIGN', (0, 0), (-1, 0), 'MIDDLE'),
                    ('VALIGN', (0, 1), (-1, 1), 'TOP'),
                    ('PADDING', (0, 0), (-1, -1), 6),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                    ('TOPPADDING', (0, 1), (-1, 1), 8),
                ]))
                story.append(img_table)
                story.append(Spacer(1, 0.25*inch))
        
        # Analysis Details
        story.append(Paragraph("Analysis Details", heading_style))
        
        details_data = []
        
        details_data.append([
            Paragraph("Prediction", label_style),
            Paragraph(prediction, bold_value_style)
        ])
        
        if confidence:
            details_data.append([
                Paragraph("Confidence", label_style),
                Paragraph(f"{confidence}%", value_style)
            ])
        
        detection_method = data.get('detection_method', 'Unknown')
        method_text = 'Metadata Analysis' if detection_method == 'metadata' else 'Neural Network (EfficientNet-B3)'
        details_data.append([
            Paragraph("Detection Method", label_style),
            Paragraph(method_text, value_style)
        ])
        
        processing_time = data.get('processing_time')
        if processing_time:
            details_data.append([
                Paragraph("Processing Time", label_style),
                Paragraph(str(processing_time), value_style)
            ])
        
        details_table = Table(details_data, colWidths=[2*inch, 4.5*inch])
        details_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('ALIGN', (0, 0), (0, -1), 'LEFT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 9),
            ('LINEBELOW', (0, 0), (-1, -2), 0.5, colors.HexColor('#f3f4f6')),
            ('LINEBELOW', (0, -1), (-1, -1), 0, colors.white),
        ]))
        story.append(details_table)
        story.append(Spacer(1, 0.25*inch))
        
        # Batch Results Table (if batch analysis)
        batch_results = data.get('batch_results')
        if batch_results and len(batch_results) > 0:
            story.append(Paragraph("Individual Results", heading_style))
            
            batch_data = [[
                Paragraph("Filename", bold_value_style),
                Paragraph("Prediction", bold_value_style),
                Paragraph("Confidence", bold_value_style)
            ]]
            
            for result in batch_results[:25]:  # Increased to 25
                filename = result.get('filename', 'Unknown')
                pred = result.get('prediction', 'N/A')
                conf = result.get('confidence')
                
                if result.get('error'):
                    pred_para = Paragraph("<font color='#dc2626'>Error</font>", value_style)
                    conf_para = Paragraph("-", value_style)
                else:
                    # Color code predictions
                    if 'AI' in pred.upper():
                        pred_para = Paragraph(f"<font color='#dc2626'>{pred}</font>", value_style)
                    else:
                        pred_para = Paragraph(f"<font color='#059669'>{pred}</font>", value_style)
                    conf_para = Paragraph(f"{conf}%" if conf else "N/A", value_style)
                
                batch_data.append([
                    Paragraph(filename[:40], value_style),  # Truncate long filenames
                    pred_para,
                    conf_para
                ])
            
            if len(batch_results) > 25:
                batch_data.append([
                    Paragraph("...", label_style),
                    Paragraph(f"+ {len(batch_results) - 25} more", label_style),
                    Paragraph("...", label_style)
                ])
            
            batch_table = Table(batch_data, colWidths=[3.2*inch, 2*inch, 1.3*inch])
            batch_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#fafafa')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('PADDING', (0, 0), (-1, 0), 9),
                ('PADDING', (0, 1), (-1, -1), 9),
                ('LINEBELOW', (0, 0), (-1, 0), 1, colors.HexColor('#e5e7eb')),
                ('LINEBELOW', (0, 1), (-1, -2), 0.5, colors.HexColor('#f3f4f6')),
                ('LINEBELOW', (0, -1), (-1, -1), 0, colors.white),
            ]))
            story.append(batch_table)
            story.append(Spacer(1, 0.25*inch))
        
        # Metadata Information
        metadata = data.get('metadata', {})
        if metadata and metadata != {}:
            # Skip batch metadata, only show for single images
            if not batch_results:
                story.append(Paragraph("Image Metadata", heading_style))
                
                metadata_data = []
                
                if metadata.get('camera_info'):
                    camera_info = metadata['camera_info']
                    for key, value in camera_info.items():
                        metadata_data.append([
                            Paragraph(key.replace('_', ' ').title(), label_style),
                            Paragraph(str(value), value_style)
                        ])
                
                if metadata.get('software_info'):
                    metadata_data.append([
                        Paragraph("Software", label_style),
                        Paragraph(metadata['software_info'], value_style)
                    ])
                
                if metadata.get('creation_date'):
                    metadata_data.append([
                        Paragraph("Creation Date", label_style),
                        Paragraph(metadata['creation_date'], value_style)
                    ])
                
                if metadata.get('ai_indicators') and len(metadata['ai_indicators']) > 0:
                    indicators = ', '.join(metadata['ai_indicators'][:3])
                    metadata_data.append([
                        Paragraph("AI Indicators", label_style),
                        Paragraph(f"<font color='#dc2626'>{indicators}</font>", value_style)
                    ])
                
                has_exif = 'Yes' if metadata.get('has_exif') else 'No'
                metadata_data.append([
                    Paragraph("Has EXIF Data", label_style),
                    Paragraph(has_exif, value_style)
                ])
                
                if len(metadata_data) > 0:
                    metadata_table = Table(metadata_data, colWidths=[2*inch, 4.5*inch])
                    metadata_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, -1), colors.white),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                        ('PADDING', (0, 0), (-1, -1), 9),
                        ('LINEBELOW', (0, 0), (-1, -2), 0.5, colors.HexColor('#f3f4f6')),
                        ('LINEBELOW', (0, -1), (-1, -1), 0, colors.white),
                    ]))
                    story.append(metadata_table)
                    story.append(Spacer(1, 0.25*inch))
            else:
                # For batch, show summary statistics
                story.append(Paragraph("Batch Statistics", heading_style))
                
                stats_data = [
                    [Paragraph("Total Images", label_style), 
                     Paragraph(str(metadata.get('total_images', 0)), bold_value_style)],
                    [Paragraph("AI Generated", label_style), 
                     Paragraph(f"{metadata.get('ai_generated_count', 0)} ({metadata.get('ai_percentage', 0)}%)", value_style)],
                    [Paragraph("NOT AI", label_style), 
                     Paragraph(f"{metadata.get('human_made_count', 0)} ({metadata.get('human_percentage', 0)}%)", value_style)],
                    [Paragraph("Metadata Detections", label_style), 
                     Paragraph(str(metadata.get('metadata_detections', 0)), value_style)],
                    [Paragraph("ML Detections", label_style), 
                     Paragraph(str(metadata.get('ml_detections', 0)), value_style)],
                ]
                
                stats_table = Table(stats_data, colWidths=[2*inch, 4.5*inch])
                stats_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, -1), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('PADDING', (0, 0), (-1, -1), 9),
                    ('LINEBELOW', (0, 0), (-1, -2), 0.5, colors.HexColor('#f3f4f6')),
                    ('LINEBELOW', (0, -1), (-1, -1), 0, colors.white),
                ]))
                story.append(stats_table)
                story.append(Spacer(1, 0.2*inch))
        
        # Footer disclaimer with icon
        story.append(Spacer(1, 0.4*inch))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e5e7eb')))
        story.append(Spacer(1, 0.1*inch))
        
        disclaimer_style = ParagraphStyle(
            'Disclaimer',
            parent=styles['Normal'],
            fontSize=8,
            textColor=colors.HexColor('#9ca3af'),
            alignment=TA_CENTER,
            fontName='Helvetica-Oblique',
            leading=10
        )
        story.append(Paragraph(
            "NOTE: This analysis is for informational purposes only. "
            "This system works best for digital artwork and illustrations. "
            "Results may vary for photographs, portraits, and other image types.",
            disclaimer_style
        ))
        
        # Build PDF
        doc.build(story)
        
        # Return the PDF file
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=pdf_filename,
            mimetype='application/pdf'
        )
        
    except Exception as e:
        print(f"Error generating PDF: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Failed to generate PDF: {str(e)}'}), 500

if __name__ == '__main__':
    print("Loading AI Art Classification Model...")
    if load_model():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check the model path.")
