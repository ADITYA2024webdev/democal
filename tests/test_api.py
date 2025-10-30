"""Tests for API endpoints."""

import pytest
import json
import io
import base64
from PIL import Image
import numpy as np
from unittest.mock import Mock, patch

# Import Flask app
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from api.app import create_app


class TestAPIEndpoints:
    """Test API endpoint functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.app = create_app()
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()
        
        # Create test image
        self.test_image = Image.new('RGB', (224, 224), color='red')
        self.test_image_bytes = io.BytesIO()
        self.test_image.save(self.test_image_bytes, format='JPEG')
        self.test_image_bytes.seek(0)
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = self.client.get('/health')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
        assert 'service' in data
        assert 'version' in data
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = self.client.get('/')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert 'message' in data
        assert 'endpoints' in data
    
    @patch('api.routes.get_predictor')
    def test_predict_endpoint_file_upload(self, mock_get_predictor):
        """Test predict endpoint with file upload."""
        # Mock predictor
        mock_predictor = Mock()
        mock_predictor.predict.return_value = {
            'predicted_class_name': 'apple',
            'confidence': 0.85,
            'nutrition': {
                'calories': 52,
                'protein': 0.3,
                'fat': 0.2,
                'carbs': 14
            }
        }
        mock_get_predictor.return_value = mock_predictor
        
        # Test file upload
        response = self.client.post(
            '/api/v1/predict',
            data={
                'image': (self.test_image_bytes, 'test.jpg'),
                'portion_weight': '150'
            },
            content_type='multipart/form-data'
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert 'data' in data
        assert 'metadata' in data
    
    @patch('api.routes.get_predictor')
    def test_predict_endpoint_base64(self, mock_get_predictor):
        """Test predict endpoint with base64 image."""
        # Mock predictor
        mock_predictor = Mock()
        mock_predictor.predict.return_value = {
            'predicted_class_name': 'banana',
            'confidence': 0.75,
            'nutrition': {
                'calories': 89,
                'protein': 1.1,
                'fat': 0.3,
                'carbs': 23
            }
        }
        mock_get_predictor.return_value = mock_predictor
        
        # Convert image to base64
        img_buffer = io.BytesIO()
        self.test_image.save(img_buffer, format='JPEG')
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        image_data = f"data:image/jpeg;base64,{img_str}"
        
        # Test JSON request
        response = self.client.post(
            '/api/v1/predict',
            json={
                'image_data': image_data,
                'portion_weight': 100,
                'top_k': 1
            },
            content_type='application/json'
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
    
    def test_predict_endpoint_no_image(self):
        """Test predict endpoint without image."""
        response = self.client.post('/api/v1/predict')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
    
    def test_predict_endpoint_invalid_file_type(self):
        """Test predict endpoint with invalid file type."""
        # Create text file
        text_file = io.BytesIO(b"This is not an image")
        
        response = self.client.post(
            '/api/v1/predict',
            data={'image': (text_file, 'test.txt')},
            content_type='multipart/form-data'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
    
    @patch('api.routes.get_predictor')
    def test_batch_predict_endpoint(self, mock_get_predictor):
        """Test batch predict endpoint."""
        # Mock predictor
        mock_predictor = Mock()
        mock_predictor.batch_predict.return_value = [
            {
                'predicted_class_name': 'apple',
                'confidence': 0.85,
                'nutrition': {'calories': 52, 'protein': 0.3, 'fat': 0.2, 'carbs': 14}
            },
            {
                'predicted_class_name': 'banana',
                'confidence': 0.75,
                'nutrition': {'calories': 89, 'protein': 1.1, 'fat': 0.3, 'carbs': 23}
            }
        ]
        mock_get_predictor.return_value = mock_predictor
        
        # Create second test image
        test_image2_bytes = io.BytesIO()
        self.test_image.save(test_image2_bytes, format='JPEG')
        test_image2_bytes.seek(0)
        
        # Test batch upload
        response = self.client.post(
            '/api/v1/batch_predict',
            data={
                'images': [
                    (self.test_image_bytes, 'test1.jpg'),
                    (test_image2_bytes, 'test2.jpg')
                ],
                'portion_weights': '100,150'
            },
            content_type='multipart/form-data'
        )
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert len(data['data']) == 2
        assert data['metadata']['batch_size'] == 2
    
    @patch('api.routes.get_predictor')
    def test_search_food_endpoint(self, mock_get_predictor):
        """Test search food endpoint."""
        # Mock predictor
        mock_predictor = Mock()
        mock_predictor.search_food.return_value = [
            {
                'name': 'apple',
                'category': 'fruits',
                'calories_per_100g': 52
            },
            {
                'name': 'apple_pie',
                'category': 'desserts',
                'calories_per_100g': 237
            }
        ]
        mock_get_predictor.return_value = mock_predictor
        
        # Test search
        response = self.client.get('/api/v1/search_food?q=apple&limit=5')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert len(data['data']) == 2
        assert data['metadata']['query'] == 'apple'
    
    def test_search_food_endpoint_no_query(self):
        """Test search food endpoint without query."""
        response = self.client.get('/api/v1/search_food')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
    
    @patch('api.routes.get_predictor')
    def test_nutrition_info_endpoint(self, mock_get_predictor):
        """Test nutrition info endpoint."""
        # Mock predictor
        mock_predictor = Mock()
        mock_predictor.get_nutrition_by_name.return_value = {
            'food_name': 'apple',
            'weight_grams': 150,
            'calories': 78,
            'protein': 0.45,
            'fat': 0.3,
            'carbs': 21
        }
        mock_get_predictor.return_value = mock_predictor
        
        # Test nutrition info
        response = self.client.get('/api/v1/nutrition_info?food_name=apple&weight=150')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert data['data']['food_name'] == 'apple'
        assert data['metadata']['weight'] == 150
    
    def test_nutrition_info_endpoint_no_food_name(self):
        """Test nutrition info endpoint without food name."""
        response = self.client.get('/api/v1/nutrition_info')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert 'error' in data
    
    @patch('api.routes.get_predictor')
    def test_nutrition_info_endpoint_not_found(self, mock_get_predictor):
        """Test nutrition info endpoint with nonexistent food."""
        # Mock predictor
        mock_predictor = Mock()
        mock_predictor.get_nutrition_by_name.return_value = None
        mock_get_predictor.return_value = mock_predictor
        
        # Test nutrition info
        response = self.client.get('/api/v1/nutrition_info?food_name=nonexistent')
        
        assert response.status_code == 404
        data = json.loads(response.data)
        assert 'error' in data
    
    @patch('api.routes.get_predictor')
    def test_status_endpoint(self, mock_get_predictor):
        """Test status endpoint."""
        # Mock predictor
        mock_predictor = Mock()
        mock_get_predictor.return_value = mock_predictor
        
        response = self.client.get('/api/v1/status')
        
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert 'api_status' in data['data']
        assert 'model_status' in data['data']
        assert 'features' in data['data']
    
    def test_file_too_large(self):
        """Test file size limit."""
        # Create large file (simulate)
        large_data = b'x' * (11 * 1024 * 1024)  # 11MB
        large_file = io.BytesIO(large_data)
        
        response = self.client.post(
            '/api/v1/predict',
            data={'image': (large_file, 'large.jpg')},
            content_type='multipart/form-data'
        )
        
        assert response.status_code == 413
    
    def test_cors_headers(self):
        """Test CORS headers are present."""
        response = self.client.get('/health')
        
        # Check for CORS headers
        assert 'Access-Control-Allow-Origin' in response.headers


class TestAPIErrorHandling:
    """Test API error handling."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.app = create_app()
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()
    
    def test_404_error(self):
        """Test 404 error handling."""
        response = self.client.get('/nonexistent-endpoint')
        
        assert response.status_code == 404
        data = json.loads(response.data)
        assert 'error' in data
        assert data['error'] == 'Not found'
    
    def test_method_not_allowed(self):
        """Test method not allowed error."""
        response = self.client.get('/api/v1/predict')  # Should be POST
        
        assert response.status_code == 405
    
    @patch('api.routes.get_predictor')
    def test_internal_server_error(self, mock_get_predictor):
        """Test internal server error handling."""
        # Mock predictor to raise exception
        mock_predictor = Mock()
        mock_predictor.predict.side_effect = Exception("Test error")
        mock_get_predictor.return_value = mock_predictor
        
        # Create test image
        test_image = Image.new('RGB', (224, 224), color='red')
        test_image_bytes = io.BytesIO()
        test_image.save(test_image_bytes, format='JPEG')
        test_image_bytes.seek(0)
        
        response = self.client.post(
            '/api/v1/predict',
            data={'image': (test_image_bytes, 'test.jpg')},
            content_type='multipart/form-data'
        )
        
        assert response.status_code == 500
        data = json.loads(response.data)
        assert 'error' in data


if __name__ == "__main__":
    pytest.main([__file__])
