"""Tests for inference pipeline."""

import pytest
import numpy as np
from unittest.mock import Mock, patch
from PIL import Image

from inference.pipeline import InferencePipeline
from inference.predictor import FoodPredictor
from inference.utils import preprocess_image, postprocess_predictions


class TestInferencePipeline:
    """Test inference pipeline functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        with patch('inference.pipeline.EnsembleModel'):
            with patch('inference.pipeline.NutritionDatabase'):
                self.pipeline = InferencePipeline()
    
    def test_pipeline_initialization(self):
        """Test pipeline initialization."""
        assert self.pipeline is not None
        assert hasattr(self.pipeline, 'preprocessor')
        assert hasattr(self.pipeline, 'nutrition_db')
        assert hasattr(self.pipeline, 'ensemble_model')
    
    def test_preprocess_image_numpy(self):
        """Test image preprocessing with numpy array."""
        # Create test image
        test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # Preprocess
        processed = self.pipeline._preprocess_image(test_image)
        
        # Check output
        assert processed.shape == (224, 224, 3)
        assert processed.dtype == np.float32
        assert 0 <= processed.min() <= processed.max() <= 1
    
    def test_preprocess_image_pil(self):
        """Test image preprocessing with PIL Image."""
        # Create test PIL image
        test_image = Image.new('RGB', (300, 400), color='red')
        
        # Preprocess
        processed = self.pipeline._preprocess_image(test_image)
        
        # Check output
        assert processed.shape == (224, 224, 3)
        assert processed.dtype == np.float32
    
    @patch('inference.pipeline.InferencePipeline._preprocess_image')
    def test_predict_from_image(self, mock_preprocess):
        """Test single image prediction."""
        # Mock preprocessing
        mock_preprocess.return_value = np.random.random((224, 224, 3))
        
        # Mock ensemble model
        mock_ensemble = Mock()
        mock_ensemble.predict_single.return_value = {
            'predicted_class_name': 'apple',
            'confidence': 0.85,
            'nutrition': {
                'calories_per_100g': 52,
                'protein_per_100g': 0.3,
                'fat_per_100g': 0.2,
                'carbs_per_100g': 14
            },
            'portion_nutrition': {
                'weight_grams': 150,
                'calories': 78,
                'protein': 0.45,
                'fat': 0.3,
                'carbs': 21
            }
        }
        self.pipeline.ensemble_model = mock_ensemble
        
        # Test prediction
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = self.pipeline.predict_from_image(test_image, portion_weight=150)
        
        # Check result
        assert isinstance(result, dict)
        assert 'predicted_class_name' in result
        assert 'confidence' in result
        assert 'pipeline_info' in result
        assert result['pipeline_info']['portion_weight'] == 150
    
    @patch('inference.pipeline.InferencePipeline._preprocess_image')
    def test_predict_batch(self, mock_preprocess):
        """Test batch prediction."""
        # Mock preprocessing
        mock_preprocess.return_value = np.random.random((224, 224, 3))
        
        # Mock ensemble model
        mock_ensemble = Mock()
        mock_ensemble.predict_single.return_value = {
            'predicted_class_name': 'test_food',
            'confidence': 0.8,
            'nutrition': {'calories_per_100g': 100}
        }
        self.pipeline.ensemble_model = mock_ensemble
        
        # Test batch prediction
        test_images = [
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        ]
        results = self.pipeline.predict_batch(test_images)
        
        # Check results
        assert len(results) == 2
        assert all('batch_index' in result for result in results)
        assert results[0]['batch_index'] == 0
        assert results[1]['batch_index'] == 1
    
    def test_error_response_creation(self):
        """Test error response creation."""
        error_response = self.pipeline._create_error_response("Test error")
        
        assert error_response['error'] is True
        assert error_response['error_message'] == "Test error"
        assert error_response['confidence'] == 0.0
        assert 'nutrition' in error_response
    
    def test_image_quality_assessment(self):
        """Test image quality assessment."""
        # Create test image
        test_image = np.random.random((224, 224, 3)).astype(np.float32)
        
        # Assess quality
        quality = self.pipeline._assess_image_quality(test_image)
        
        # Check output
        assert isinstance(quality, dict)
        assert 'brightness' in quality
        assert 'contrast' in quality
        assert 'quality_score' in quality
        assert 0 <= quality['quality_score'] <= 1
    
    def test_macro_percentage_calculation(self):
        """Test macronutrient percentage calculation."""
        nutrition = {
            'protein': 10,  # 40 calories
            'fat': 5,       # 45 calories
            'carbs': 15     # 60 calories
        }
        # Total: 145 calories
        
        percentages = self.pipeline._calculate_macro_percentages(nutrition)
        
        # Check percentages
        assert abs(percentages['protein_percent'] - (40/145)*100) < 0.1
        assert abs(percentages['fat_percent'] - (45/145)*100) < 0.1
        assert abs(percentages['carb_percent'] - (60/145)*100) < 0.1
        
        # Check they sum to 100%
        total = (percentages['protein_percent'] + 
                percentages['fat_percent'] + 
                percentages['carb_percent'])
        assert abs(total - 100) < 0.1


class TestFoodPredictor:
    """Test food predictor high-level API."""
    
    def setup_method(self):
        """Setup test fixtures."""
        with patch('inference.predictor.InferencePipeline'):
            self.predictor = FoodPredictor()
    
    def test_predictor_initialization(self):
        """Test predictor initialization."""
        assert self.predictor is not None
        assert hasattr(self.predictor, 'pipeline')
    
    def test_predict_method(self):
        """Test predict method."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.predict_from_image.return_value = {
            'predicted_class_name': 'banana',
            'confidence': 0.9
        }
        self.predictor.pipeline = mock_pipeline
        
        # Test prediction
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        result = self.predictor.predict(test_image, portion_weight=120, top_k=3)
        
        # Check that pipeline method was called correctly
        mock_pipeline.predict_from_image.assert_called_once_with(
            test_image, 120, return_top_k=3
        )
        assert result['predicted_class_name'] == 'banana'
    
    def test_batch_predict_method(self):
        """Test batch predict method."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.predict_batch.return_value = [
            {'predicted_class_name': 'apple'},
            {'predicted_class_name': 'orange'}
        ]
        self.predictor.pipeline = mock_pipeline
        
        # Test batch prediction
        test_images = [
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        ]
        results = self.predictor.batch_predict(test_images, [100, 150])
        
        # Check results
        mock_pipeline.predict_batch.assert_called_once_with(test_images, [100, 150])
        assert len(results) == 2
    
    def test_search_food_method(self):
        """Test search food method."""
        # Mock pipeline
        mock_pipeline = Mock()
        mock_pipeline.search_foods.return_value = [
            {'name': 'apple', 'category': 'fruits'}
        ]
        self.predictor.pipeline = mock_pipeline
        
        # Test search
        results = self.predictor.search_food("apple", limit=5)
        
        # Check results
        mock_pipeline.search_foods.assert_called_once_with("apple", 5)
        assert len(results) == 1
        assert results[0]['name'] == 'apple'


class TestInferenceUtils:
    """Test inference utility functions."""
    
    def test_preprocess_image_function(self):
        """Test standalone preprocess image function."""
        # Create test image
        test_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # Preprocess
        processed = preprocess_image(test_image, target_size=(224, 224))
        
        # Check output
        assert processed.shape == (224, 224, 3)
        assert processed.dtype == np.float32
        assert 0 <= processed.min() <= processed.max() <= 1
    
    def test_postprocess_predictions_function(self):
        """Test postprocess predictions function."""
        # Create test predictions
        predictions = {
            'nutrition': {
                'calories': 123.456789,
                'protein': 5.123456,
                'fat': 2.987654,
                'carbs': 25.111111
            },
            'portion_nutrition': {
                'calories': 185.185185,
                'protein': 7.685185,
                'fat': 4.481481,
                'carbs': 37.666666
            },
            'top_predictions': [
                {
                    'nutrition_per_100g': {
                        'calories_per_100g': 123.456789,
                        'protein_per_100g': 5.123456
                    },
                    'portion_nutrition': {
                        'calories': 185.185185,
                        'protein': 7.685185
                    }
                }
            ]
        }
        
        # Postprocess
        processed = postprocess_predictions(predictions)
        
        # Check rounding
        assert processed['nutrition']['calories'] == 123.46
        assert processed['nutrition']['protein'] == 5.12
        assert processed['portion_nutrition']['calories'] == 185.19
        assert processed['top_predictions'][0]['nutrition_per_100g']['calories_per_100g'] == 123.46
    
    def test_postprocess_predictions_empty(self):
        """Test postprocess predictions with empty data."""
        predictions = {}
        processed = postprocess_predictions(predictions)
        assert processed == {}
    
    def test_postprocess_predictions_partial(self):
        """Test postprocess predictions with partial data."""
        predictions = {
            'nutrition': {
                'calories': 123.456
            },
            'other_data': 'unchanged'
        }
        
        processed = postprocess_predictions(predictions)
        
        assert processed['nutrition']['calories'] == 123.46
        assert processed['other_data'] == 'unchanged'


if __name__ == "__main__":
    pytest.main([__file__])
