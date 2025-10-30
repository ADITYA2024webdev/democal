"""API routes for DemoCal backend."""

import os
import sys
import io
import base64
from pathlib import Path
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import logging

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from inference.predictor import FoodPredictor
from inference.utils import postprocess_predictions
from utils.config import get_config

# Create blueprint
api_bp = Blueprint('api', __name__)

# Initialize predictor (lazy loading)
predictor = None
logger = logging.getLogger(__name__)


def get_predictor():
    """Get or initialize the predictor."""
    global predictor
    if predictor is None:
        try:
            # Try to load trained models
            models_dir = Path('models')
            classification_path = models_dir / 'classification' / 'food_classifier.h5'
            nutrition_path = models_dir / 'regression' / 'nutrition_regressor.h5'
            class_names_path = models_dir / 'class_names.json'
            
            predictor = FoodPredictor(
                classification_model_path=str(classification_path) if classification_path.exists() else None,
                nutrition_model_path=str(nutrition_path) if nutrition_path.exists() else None,
                class_names_path=str(class_names_path) if class_names_path.exists() else None
            )
            logger.info("Predictor initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing predictor: {e}")
            # Initialize with default models for demo
            predictor = FoodPredictor()
            logger.warning("Using default predictor - train models for better performance")
    
    return predictor


def allowed_file(filename):
    """Check if file extension is allowed."""
    config = get_config()
    allowed_extensions = config.get('api.allowed_extensions', ['jpg', 'jpeg', 'png', 'bmp'])
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions


def process_image_data(image_data):
    """Process image data from request."""
    try:
        # Handle base64 encoded images
        if isinstance(image_data, str) and image_data.startswith('data:image'):
            # Extract base64 data
            header, data = image_data.split(',', 1)
            image_bytes = base64.b64decode(data)
            image = Image.open(io.BytesIO(image_bytes))
            return np.array(image)
        
        # Handle file uploads
        elif hasattr(image_data, 'read'):
            image = Image.open(image_data)
            return np.array(image)
        
        else:
            raise ValueError("Unsupported image data format")
            
    except Exception as e:
        logger.error(f"Error processing image data: {e}")
        raise ValueError(f"Invalid image data: {e}")


@api_bp.route('/predict', methods=['POST'])
def predict():
    """Predict nutrition from a single image."""
    try:
        # Check if image is provided
        if 'image' not in request.files and 'image_data' not in request.json:
            return jsonify({
                'error': 'No image provided',
                'message': 'Please provide an image file or base64 image data'
            }), 400
        
        # Get parameters
        portion_weight = float(request.form.get('portion_weight', 100.0))
        top_k = int(request.form.get('top_k', 1))
        
        # Process image
        if 'image' in request.files:
            file = request.files['image']
            if file.filename == '':
                return jsonify({
                    'error': 'No file selected',
                    'message': 'Please select a file'
                }), 400
            
            if not allowed_file(file.filename):
                return jsonify({
                    'error': 'Invalid file type',
                    'message': 'Please upload a valid image file (jpg, jpeg, png, bmp)'
                }), 400
            
            image_array = process_image_data(file)
        
        else:
            # Handle JSON request with base64 image
            data = request.get_json()
            if not data or 'image_data' not in data:
                return jsonify({
                    'error': 'No image data provided',
                    'message': 'Please provide image_data in JSON request'
                }), 400
            
            portion_weight = data.get('portion_weight', 100.0)
            top_k = data.get('top_k', 1)
            image_array = process_image_data(data['image_data'])
        
        # Get predictor and make prediction
        food_predictor = get_predictor()
        result = food_predictor.predict(image_array, portion_weight, top_k)
        
        # Postprocess results
        result = postprocess_predictions(result)
        
        return jsonify({
            'success': True,
            'data': result,
            'metadata': {
                'portion_weight': portion_weight,
                'top_k': top_k,
                'model_version': '1.0.0'
            }
        })
        
    except ValueError as e:
        return jsonify({
            'error': 'Invalid input',
            'message': str(e)
        }), 400
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({
            'error': 'Prediction failed',
            'message': 'An error occurred during prediction'
        }), 500


@api_bp.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Predict nutrition for multiple images."""
    try:
        # Check if images are provided
        if 'images' not in request.files:
            return jsonify({
                'error': 'No images provided',
                'message': 'Please provide image files'
            }), 400
        
        files = request.files.getlist('images')
        if not files or all(f.filename == '' for f in files):
            return jsonify({
                'error': 'No files selected',
                'message': 'Please select image files'
            }), 400
        
        # Get parameters
        portion_weights_str = request.form.get('portion_weights', '')
        if portion_weights_str:
            portion_weights = [float(w.strip()) for w in portion_weights_str.split(',')]
        else:
            portion_weights = [100.0] * len(files)
        
        # Ensure portion_weights matches number of files
        if len(portion_weights) != len(files):
            portion_weights = [100.0] * len(files)
        
        # Process images
        images = []
        for file in files:
            if not allowed_file(file.filename):
                return jsonify({
                    'error': 'Invalid file type',
                    'message': f'File {file.filename} is not a valid image type'
                }), 400
            
            image_array = process_image_data(file)
            images.append(image_array)
        
        # Get predictor and make predictions
        food_predictor = get_predictor()
        results = food_predictor.batch_predict(images, portion_weights)
        
        # Postprocess results
        results = [postprocess_predictions(result) for result in results]
        
        return jsonify({
            'success': True,
            'data': results,
            'metadata': {
                'batch_size': len(images),
                'portion_weights': portion_weights,
                'model_version': '1.0.0'
            }
        })
        
    except ValueError as e:
        return jsonify({
            'error': 'Invalid input',
            'message': str(e)
        }), 400
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({
            'error': 'Batch prediction failed',
            'message': 'An error occurred during batch prediction'
        }), 500


@api_bp.route('/search_food', methods=['GET'])
def search_food():
    """Search for food items in the database."""
    try:
        query = request.args.get('q', '').strip()
        if not query:
            return jsonify({
                'error': 'No query provided',
                'message': 'Please provide a search query'
            }), 400
        
        limit = int(request.args.get('limit', 10))
        limit = min(limit, 50)  # Cap at 50 results
        
        # Get predictor and search
        food_predictor = get_predictor()
        results = food_predictor.search_food(query, limit)
        
        return jsonify({
            'success': True,
            'data': results,
            'metadata': {
                'query': query,
                'limit': limit,
                'result_count': len(results)
            }
        })
        
    except Exception as e:
        logger.error(f"Search error: {e}")
        return jsonify({
            'error': 'Search failed',
            'message': 'An error occurred during search'
        }), 500


@api_bp.route('/nutrition_info', methods=['GET'])
def nutrition_info():
    """Get nutrition information for a specific food."""
    try:
        food_name = request.args.get('food_name', '').strip()
        if not food_name:
            return jsonify({
                'error': 'No food name provided',
                'message': 'Please provide a food name'
            }), 400
        
        weight = float(request.args.get('weight', 100.0))
        
        # Get predictor and nutrition info
        food_predictor = get_predictor()
        result = food_predictor.get_nutrition_by_name(food_name, weight)
        
        if result is None:
            return jsonify({
                'error': 'Food not found',
                'message': f'No nutrition information found for "{food_name}"'
            }), 404
        
        return jsonify({
            'success': True,
            'data': result,
            'metadata': {
                'food_name': food_name,
                'weight': weight
            }
        })
        
    except ValueError as e:
        return jsonify({
            'error': 'Invalid input',
            'message': str(e)
        }), 400
    
    except Exception as e:
        logger.error(f"Nutrition info error: {e}")
        return jsonify({
            'error': 'Failed to get nutrition info',
            'message': 'An error occurred while retrieving nutrition information'
        }), 500


@api_bp.route('/status', methods=['GET'])
def status():
    """Get API status and model information."""
    try:
        food_predictor = get_predictor()
        
        return jsonify({
            'success': True,
            'data': {
                'api_status': 'running',
                'model_status': 'loaded',
                'version': '1.0.0',
                'supported_formats': ['jpg', 'jpeg', 'png', 'bmp'],
                'max_file_size': current_app.config.get('MAX_CONTENT_LENGTH', 0),
                'features': [
                    'single_image_prediction',
                    'batch_prediction',
                    'food_search',
                    'nutrition_lookup'
                ]
            }
        })
        
    except Exception as e:
        logger.error(f"Status check error: {e}")
        return jsonify({
            'success': False,
            'error': 'Status check failed',
            'message': str(e)
        }), 500
