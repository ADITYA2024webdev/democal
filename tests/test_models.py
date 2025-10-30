"""Tests for model modules."""

import pytest
import numpy as np
import tensorflow as tf
from unittest.mock import Mock, patch

from models.classification import FoodClassifier, create_classification_model
from models.regression import NutritionRegressor, create_nutrition_model
from models.ensemble import EnsembleModel


class TestFoodClassifier:
    """Test food classification model."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.num_classes = 5
        self.classifier = FoodClassifier(
            num_classes=self.num_classes,
            input_shape=(224, 224, 3)
        )
    
    def test_model_creation(self):
        """Test model creation."""
        assert self.classifier.model is not None
        assert self.classifier.num_classes == self.num_classes
        
        # Check input shape
        input_shape = self.classifier.model.input_shape
        assert input_shape == (None, 224, 224, 3)
        
        # Check output shape
        output_shape = self.classifier.model.output_shape
        assert output_shape == (None, self.num_classes)
    
    def test_model_compilation(self):
        """Test model compilation."""
        self.classifier.compile_model()
        
        # Check if model is compiled
        assert self.classifier.model.optimizer is not None
        assert self.classifier.model.loss is not None
    
    def test_prediction_shape(self):
        """Test prediction output shape."""
        # Create dummy input
        dummy_input = np.random.random((2, 224, 224, 3)).astype(np.float32)
        
        # Make prediction
        predictions = self.classifier.predict(dummy_input)
        
        # Check output shape
        assert predictions.shape == (2, self.num_classes)
        
        # Check if probabilities sum to 1
        prob_sums = np.sum(predictions, axis=1)
        np.testing.assert_allclose(prob_sums, 1.0, rtol=1e-5)
    
    def test_predict_classes(self):
        """Test class prediction."""
        # Create dummy input
        dummy_input = np.random.random((3, 224, 224, 3)).astype(np.float32)
        
        # Predict classes
        predicted_classes = self.classifier.predict_classes(dummy_input)
        
        # Check output
        assert predicted_classes.shape == (3,)
        assert all(0 <= cls < self.num_classes for cls in predicted_classes)


class TestCreateClassificationModel:
    """Test classification model creation function."""
    
    def test_efficientnet_model(self):
        """Test EfficientNet model creation."""
        model = create_classification_model(
            num_classes=10,
            architecture="efficientnet_b0"
        )
        
        assert model is not None
        assert model.input_shape == (None, 224, 224, 3)
        assert model.output_shape == (None, 10)
    
    def test_resnet_model(self):
        """Test ResNet model creation."""
        model = create_classification_model(
            num_classes=10,
            architecture="resnet50"
        )
        
        assert model is not None
        assert model.input_shape == (None, 224, 224, 3)
        assert model.output_shape == (None, 10)
    
    def test_mobilenet_model(self):
        """Test MobileNet model creation."""
        model = create_classification_model(
            num_classes=10,
            architecture="mobilenet_v2"
        )
        
        assert model is not None
        assert model.input_shape == (None, 224, 224, 3)
        assert model.output_shape == (None, 10)
    
    def test_invalid_architecture(self):
        """Test invalid architecture handling."""
        with pytest.raises(ValueError):
            create_classification_model(
                num_classes=10,
                architecture="invalid_architecture"
            )


class TestNutritionRegressor:
    """Test nutrition regression model."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.input_features = 1280
        self.output_units = 4
        self.regressor = NutritionRegressor(
            input_features=self.input_features,
            output_units=self.output_units
        )
    
    def test_model_creation(self):
        """Test model creation."""
        assert self.regressor.model is not None
        assert self.regressor.input_features == self.input_features
        assert self.regressor.output_units == self.output_units
        
        # Check input shape
        input_shape = self.regressor.model.input_shape
        assert input_shape == (None, self.input_features)
        
        # Check output shape
        output_shape = self.regressor.model.output_shape
        assert output_shape == (None, self.output_units)
    
    def test_model_compilation(self):
        """Test model compilation."""
        self.regressor.compile_model()
        
        # Check if model is compiled
        assert self.regressor.model.optimizer is not None
        assert self.regressor.model.loss is not None
    
    def test_prediction_shape(self):
        """Test prediction output shape."""
        # Create dummy input
        dummy_input = np.random.random((3, self.input_features)).astype(np.float32)
        
        # Make prediction
        predictions = self.regressor.predict(dummy_input)
        
        # Check output shape
        assert predictions.shape == (3, self.output_units)
        
        # Check if outputs are reasonable (positive values for nutrition)
        assert np.all(predictions >= 0)  # Nutrition values should be non-negative


class TestCreateNutritionModel:
    """Test nutrition model creation function."""
    
    def test_default_model(self):
        """Test default nutrition model creation."""
        model = create_nutrition_model()
        
        assert model is not None
        assert model.input_shape == (None, 1280)
        assert model.output_shape == (None, 4)
    
    def test_custom_architecture(self):
        """Test custom architecture."""
        model = create_nutrition_model(
            input_features=512,
            hidden_units=[256, 128, 64],
            output_units=6
        )
        
        assert model is not None
        assert model.input_shape == (None, 512)
        assert model.output_shape == (None, 6)
    
    def test_model_layers(self):
        """Test model layer structure."""
        model = create_nutrition_model(
            hidden_units=[128, 64]
        )
        
        # Check that model has expected number of layers
        # Input + 2 hidden layers + output = multiple layers with batch norm and dropout
        assert len(model.layers) > 4


class TestEnsembleModel:
    """Test ensemble model functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        # Mock the model loading to avoid file dependencies
        with patch('models.ensemble.keras.models.load_model'):
            with patch('models.ensemble.create_feature_extractor'):
                self.ensemble = EnsembleModel(
                    num_classes=5,
                    confidence_threshold=0.7
                )
    
    def test_ensemble_initialization(self):
        """Test ensemble model initialization."""
        assert self.ensemble.num_classes == 5
        assert self.ensemble.confidence_threshold == 0.7
    
    @patch('models.ensemble.EnsembleModel._load_models')
    def test_predict_single_shape(self, mock_load):
        """Test single image prediction shape."""
        # Mock the models
        mock_classification = Mock()
        mock_classification.predict.return_value = np.array([[0.1, 0.8, 0.05, 0.03, 0.02]])
        
        mock_feature_extractor = Mock()
        mock_feature_extractor.predict.return_value = np.random.random((1, 1280))
        
        mock_nutrition = Mock()
        mock_nutrition.predict.return_value = np.array([[250, 15, 8, 30]])
        
        self.ensemble.classification_model = mock_classification
        self.ensemble.feature_extractor = mock_feature_extractor
        self.ensemble.nutrition_model = mock_nutrition
        
        # Create dummy image
        dummy_image = np.random.random((224, 224, 3)).astype(np.float32)
        
        # Make prediction
        result = self.ensemble.predict_single(dummy_image)
        
        # Check result structure
        assert isinstance(result, dict)
        assert 'predicted_class_index' in result
        assert 'confidence' in result
        assert 'nutrition' in result
    
    def test_confidence_threshold(self):
        """Test confidence threshold functionality."""
        # Test with different thresholds
        ensemble_high = EnsembleModel(confidence_threshold=0.9)
        ensemble_low = EnsembleModel(confidence_threshold=0.3)
        
        assert ensemble_high.confidence_threshold == 0.9
        assert ensemble_low.confidence_threshold == 0.3


class TestModelIntegration:
    """Test model integration and compatibility."""
    
    def test_classification_to_regression_pipeline(self):
        """Test pipeline from classification to regression."""
        # Create classification model
        classifier = FoodClassifier(num_classes=5)
        classifier.compile_model()
        
        # Create dummy data
        dummy_images = np.random.random((2, 224, 224, 3)).astype(np.float32)
        
        # Get classification predictions
        class_predictions = classifier.predict(dummy_images)
        
        # Extract features (simulate feature extraction)
        # In real scenario, this would be from a feature extractor layer
        dummy_features = np.random.random((2, 1280)).astype(np.float32)
        
        # Create nutrition model
        regressor = NutritionRegressor(input_features=1280)
        regressor.compile_model()
        
        # Get nutrition predictions
        nutrition_predictions = regressor.predict(dummy_features)
        
        # Check compatibility
        assert class_predictions.shape[0] == nutrition_predictions.shape[0]
        assert class_predictions.shape[1] == 5  # num_classes
        assert nutrition_predictions.shape[1] == 4  # nutrition outputs
    
    def test_model_save_load_compatibility(self):
        """Test model save/load compatibility."""
        import tempfile
        import os
        
        # Create and compile model
        classifier = FoodClassifier(num_classes=3)
        classifier.compile_model()
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix='.h5', delete=False)
        temp_file.close()
        
        try:
            # Save model
            classifier.save_model(temp_file.name)
            
            # Create new classifier and load model
            new_classifier = FoodClassifier(num_classes=3)
            new_classifier.load_model(temp_file.name)
            
            # Test that loaded model works
            dummy_input = np.random.random((1, 224, 224, 3)).astype(np.float32)
            predictions = new_classifier.predict(dummy_input)
            
            assert predictions.shape == (1, 3)
            
        finally:
            # Clean up
            os.unlink(temp_file.name)


if __name__ == "__main__":
    pytest.main([__file__])
