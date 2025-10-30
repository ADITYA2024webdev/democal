"""Flask application factory for DemoCal API."""

import os
import sys
from pathlib import Path
from flask import Flask, jsonify
from flask_cors import CORS
import logging

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from utils.config import get_config


def create_app(config_name: str = 'default') -> Flask:
    """
    Create Flask application.
    
    Args:
        config_name: Configuration name
        
    Returns:
        Flask application instance
    """
    app = Flask(__name__)
    
    # Load configuration
    config = get_config()
    api_config = config.get('api', {})
    
    # Configure Flask app
    app.config['MAX_CONTENT_LENGTH'] = api_config.get('max_file_size', 10 * 1024 * 1024)  # 10MB
    app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key')
    app.config['DEBUG'] = api_config.get('debug', False)
    
    # Enable CORS
    CORS(app, origins=['*'])
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Register blueprints
    from .routes import api_bp
    app.register_blueprint(api_bp, url_prefix='/api/v1')
    
    # Error handlers
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            'error': 'Not found',
            'message': 'The requested resource was not found'
        }), 404
    
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({
            'error': 'Bad request',
            'message': 'Invalid request data'
        }), 400
    
    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({
            'error': 'Internal server error',
            'message': 'An unexpected error occurred'
        }), 500
    
    @app.errorhandler(413)
    def file_too_large(error):
        return jsonify({
            'error': 'File too large',
            'message': f'File size exceeds maximum allowed size of {app.config["MAX_CONTENT_LENGTH"]} bytes'
        }), 413
    
    # Health check endpoint
    @app.route('/health')
    def health_check():
        return jsonify({
            'status': 'healthy',
            'service': 'DemoCal API',
            'version': '1.0.0'
        })
    
    # Root endpoint
    @app.route('/')
    def root():
        return jsonify({
            'message': 'Welcome to DemoCal API',
            'version': '1.0.0',
            'endpoints': {
                'health': '/health',
                'api': '/api/v1',
                'predict': '/api/v1/predict',
                'batch_predict': '/api/v1/batch_predict',
                'search_food': '/api/v1/search_food',
                'nutrition_info': '/api/v1/nutrition_info'
            }
        })
    
    return app


if __name__ == '__main__':
    app = create_app()
    config = get_config()
    api_config = config.get('api', {})
    
    app.run(
        host=api_config.get('host', '0.0.0.0'),
        port=api_config.get('port', 8000),
        debug=api_config.get('debug', False)
    )
