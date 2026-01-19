import os
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json

app = Flask(__name__, static_folder='frontend/build', static_url_path='')
CORS(app)

# Ensure static folder exists
if not os.path.exists('frontend/build'):
    print("⚠️  Warning: frontend/build folder not found!")
    print("   Please run: cd frontend && npm run build")

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MODEL_PATH = 'best_model_82approach.keras'
IMG_SIZE = (224, 224)
CLASS_NAMES = ['HGC', 'LGC', 'NST', 'NTL']

# Create upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global model variable
model = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_green_clahe(image_path):
    """Preprocess image using green channel extraction and CLAHE"""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Extract GREEN channel
    green_channel = img[:, :, 1]

    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(5, 5))
    enhanced = clahe.apply(green_channel)

    # Convert to 3-channel (grayscale replicated)
    enhanced_3ch = cv2.merge([enhanced, enhanced, enhanced])

    return enhanced_3ch

def load_model():
    """Load the trained model"""
    global model
    if model is None:
        model_path = os.path.abspath(MODEL_PATH)
        if os.path.exists(model_path):
            try:
                print(f"Loading model from: {model_path}")
                model = tf.keras.models.load_model(model_path)
                print(f"✅ Model loaded successfully!")
                print(f"   Model input shape: {model.input_shape}")
                print(f"   Model output shape: {model.output_shape}")
            except Exception as e:
                print(f"❌ Error loading model: {e}")
                import traceback
                traceback.print_exc()
                model = None
        else:
            print(f"⚠️  Model file not found at {model_path}")
            print(f"   Current directory: {os.getcwd()}")
            print("   Please ensure best_model_82approach.keras is in the project root.")
    return model

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_exists = os.path.exists(MODEL_PATH)
    model_loaded = model is not None
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'model_exists': model_exists,
        'model_path': MODEL_PATH
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict endpoint for image classification"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: png, jpg, jpeg, gif, bmp'}), 400
    
    # Load model (use global variable)
    global model
    model = load_model()
    if model is None:
        return jsonify({
            'error': f'Model not loaded. Model file not found at: {MODEL_PATH}',
            'model_path': MODEL_PATH,
            'model_exists': os.path.exists(MODEL_PATH)
        }), 503
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Preprocess image
        processed_img = preprocess_green_clahe(filepath)
        
        # Resize
        processed_img = cv2.resize(processed_img, IMG_SIZE)
        
        # Normalize
        processed_img = processed_img.astype(np.float32) / 255.0
        
        # Add batch dimension
        processed_img = np.expand_dims(processed_img, axis=0)
        
        # Make prediction
        print(f"Making prediction with model...")
        print(f"Input shape: {processed_img.shape}")
        predictions = model.predict(processed_img, verbose=0)
        print(f"Raw predictions: {predictions[0]}")
        
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        
        print(f"✅ Predicted class: {predicted_class} (confidence: {confidence:.4f})")
        
        # Get all class probabilities
        class_probabilities = {
            CLASS_NAMES[i]: float(predictions[0][i]) 
            for i in range(len(CLASS_NAMES))
        }
        
        # Clean up uploaded file
        os.remove(filepath)
        
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence,
            'probabilities': class_probabilities,
            'class_names': CLASS_NAMES
        })
    
    except Exception as e:
        # Clean up on error
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/classes', methods=['GET'])
def get_classes():
    """Get available class names"""
    return jsonify({
        'classes': CLASS_NAMES,
        'descriptions': {
            'HGC': 'High-Grade Carcinoma',
            'LGC': 'Low-Grade Carcinoma',
            'NST': 'Non-Tumorous Tissue',
            'NTL': 'Normal Tissue'
        }
    })

# Serve React app static files (CSS, JS, etc.)
@app.route('/static/<path:filename>')
def static_files(filename):
    try:
        return send_from_directory(os.path.join(app.static_folder, 'static'), filename)
    except:
        return "File not found", 404

# Serve React app - catch all routes
@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve(path):
    # Skip API routes
    if path.startswith('api/'):
        return "Not found", 404
    
    # Serve static files if they exist
    if path and path != '':
        static_path = os.path.join(app.static_folder, path)
        if os.path.exists(static_path) and os.path.isfile(static_path):
            return send_from_directory(app.static_folder, path)
    
    # For all other routes, serve index.html (React Router will handle routing)
    try:
        return send_from_directory(app.static_folder, 'index.html')
    except Exception as e:
        return f"Error serving index.html: {str(e)}", 500

if __name__ == '__main__':
    print("=" * 50)
    print("Starting Flask server...")
    print(f"Model path: {MODEL_PATH}")
    print(f"Model exists: {os.path.exists(MODEL_PATH)}")
    print(f"Static folder: {app.static_folder}")
    print(f"Static folder exists: {os.path.exists(app.static_folder)}")
    print("=" * 50)
    
    print("\nStarting server on http://0.0.0.0:5000")
    print("Open http://localhost:5000 in your browser")
    print("Model will load on first prediction request...\n")
    
    # Don't load model on startup - load it lazily on first request
    # This allows the server to start immediately
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
