"""Ensemble model combining classification and nutrition estimation."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import List, Dict, Tuple, Optional
import logging

from .classification import FoodClassifier, create_feature_extractor
from .regression import NutritionRegressor


class EnsembleModel:
    """Ensemble model for food classification and nutrition estimation."""
    
    def __init__(self,
                 classification_model_path: Optional[str] = None,
                 nutrition_model_path: Optional[str] = None,
                 feature_extractor_architecture: str = "efficientnet_b0",
                 num_classes: int = 101,
                 confidence_threshold: float = 0.7):
        """
        Initialize ensemble model.
        
        Args:
            classification_model_path: Path to trained classification model
            nutrition_model_path: Path to trained nutrition model
            feature_extractor_architecture: Architecture for feature extraction
            num_classes: Number of food classes
            confidence_threshold: Minimum confidence for predictions
        """
        self.classification_model_path = classification_model_path
        self.nutrition_model_path = nutrition_model_path
        self.feature_extractor_architecture = feature_extractor_architecture
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize models
        self.feature_extractor = None
        self.classification_model = None
        self.nutrition_model = None
        
        self._load_models()
    
    def _load_models(self) -> None:
        """Load the component models."""
        try:
            # Create feature extractor
            self.feature_extractor = create_feature_extractor(
                architecture=self.feature_extractor_architecture
            )
            self.logger.info("Feature extractor created")
            
            # Load classification model
            if self.classification_model_path:
                self.classification_model = keras.models.load_model(
                    self.classification_model_path
                )
                self.logger.info(f"Classification model loaded from {self.classification_model_path}")
            else:
                # Create default classification model
                classifier = FoodClassifier(num_classes=self.num_classes)
                self.classification_model = classifier.model
                self.logger.info("Default classification model created")
            
            # Load nutrition model
            if self.nutrition_model_path:
                self.nutrition_model = keras.models.load_model(
                    self.nutrition_model_path
                )
                self.logger.info(f"Nutrition model loaded from {self.nutrition_model_path}")
            else:
                # Create default nutrition model
                regressor = NutritionRegressor()
                self.nutrition_model = regressor.model
                self.logger.info("Default nutrition model created")
                
        except Exception as e:
            self.logger.error(f"Error loading models: {e}")
            raise
    
    def predict(self, 
                images: np.ndarray,
                class_names: List[str] = None,
                return_features: bool = False) -> Dict:
        """
        Make predictions on images.
        
        Args:
            images: Array of preprocessed images
            class_names: List of class names for mapping
            return_features: Whether to return extracted features
            
        Returns:
            Dictionary containing predictions
        """
        try:
            # Extract features
            features = self.feature_extractor.predict(images)
            
            # Classification predictions
            classification_probs = self.classification_model.predict(images)
            predicted_classes = np.argmax(classification_probs, axis=1)
            confidence_scores = np.max(classification_probs, axis=1)
            
            # Nutrition predictions
            nutrition_predictions = self.nutrition_model.predict(features)
            
            # Prepare results
            results = {
                'predictions': [],
                'batch_summary': {
                    'total_images': len(images),
                    'high_confidence_predictions': np.sum(confidence_scores >= self.confidence_threshold),
                    'average_confidence': float(np.mean(confidence_scores))
                }
            }
            
            # Process each image
            for i in range(len(images)):
                prediction = {
                    'image_index': i,
                    'predicted_class_index': int(predicted_classes[i]),
                    'confidence': float(confidence_scores[i]),
                    'classification_probabilities': classification_probs[i].tolist(),
                    'nutrition': {
                        'calories_per_100g': float(nutrition_predictions[i][0]),
                        'protein_per_100g': float(nutrition_predictions[i][1]),
                        'fat_per_100g': float(nutrition_predictions[i][2]),
                        'carbs_per_100g': float(nutrition_predictions[i][3])
                    },
                    'high_confidence': confidence_scores[i] >= self.confidence_threshold
                }
                
                # Add class name if provided
                if class_names and predicted_classes[i] < len(class_names):
                    prediction['predicted_class_name'] = class_names[predicted_classes[i]]
                
                # Add features if requested
                if return_features:
                    prediction['features'] = features[i].tolist()
                
                results['predictions'].append(prediction)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error during prediction: {e}")
            raise
    
    def predict_single(self, 
                      image: np.ndarray,
                      class_names: List[str] = None,
                      portion_weight: float = 100.0) -> Dict:
        """
        Make prediction on a single image.
        
        Args:
            image: Single preprocessed image
            class_names: List of class names
            portion_weight: Weight of the portion in grams
            
        Returns:
            Prediction dictionary
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Get predictions
        results = self.predict(image, class_names)
        
        if not results['predictions']:
            return {}
        
        prediction = results['predictions'][0]
        
        # Calculate nutrition for specific portion weight
        nutrition_per_100g = prediction['nutrition']
        factor = portion_weight / 100.0
        
        prediction['portion_nutrition'] = {
            'weight_grams': portion_weight,
            'calories': nutrition_per_100g['calories_per_100g'] * factor,
            'protein': nutrition_per_100g['protein_per_100g'] * factor,
            'fat': nutrition_per_100g['fat_per_100g'] * factor,
            'carbs': nutrition_per_100g['carbs_per_100g'] * factor
        }
        
        return prediction
    
    def get_top_predictions(self, 
                           image: np.ndarray,
                           class_names: List[str] = None,
                           top_k: int = 5) -> List[Dict]:
        """
        Get top-k predictions for an image.
        
        Args:
            image: Single preprocessed image
            class_names: List of class names
            top_k: Number of top predictions to return
            
        Returns:
            List of top predictions
        """
        # Ensure image has batch dimension
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        # Get classification probabilities
        classification_probs = self.classification_model.predict(image)[0]
        
        # Get top-k indices
        top_indices = np.argsort(classification_probs)[-top_k:][::-1]
        
        # Extract features for nutrition prediction
        features = self.feature_extractor.predict(image)
        nutrition_pred = self.nutrition_model.predict(features)[0]
        
        # Prepare top predictions
        top_predictions = []
        for idx in top_indices:
            prediction = {
                'class_index': int(idx),
                'confidence': float(classification_probs[idx]),
                'nutrition': {
                    'calories_per_100g': float(nutrition_pred[0]),
                    'protein_per_100g': float(nutrition_pred[1]),
                    'fat_per_100g': float(nutrition_pred[2]),
                    'carbs_per_100g': float(nutrition_pred[3])
                }
            }
            
            if class_names and idx < len(class_names):
                prediction['class_name'] = class_names[idx]
            
            top_predictions.append(prediction)
        
        return top_predictions
    
    def evaluate_ensemble(self, 
                         test_images: np.ndarray,
                         test_labels: np.ndarray,
                         test_nutrition: np.ndarray,
                         class_names: List[str] = None) -> Dict:
        """
        Evaluate the ensemble model.
        
        Args:
            test_images: Test images
            test_labels: True class labels
            test_nutrition: True nutrition values
            class_names: List of class names
            
        Returns:
            Evaluation metrics
        """
        # Get predictions
        results = self.predict(test_images, class_names)
        
        # Extract predictions
        predicted_classes = [p['predicted_class_index'] for p in results['predictions']]
        predicted_nutrition = np.array([
            [p['nutrition']['calories_per_100g'],
             p['nutrition']['protein_per_100g'],
             p['nutrition']['fat_per_100g'],
             p['nutrition']['carbs_per_100g']]
            for p in results['predictions']
        ])
        
        # Calculate classification metrics
        classification_accuracy = np.mean(np.array(predicted_classes) == test_labels)
        
        # Calculate nutrition metrics
        nutrition_mae = np.mean(np.abs(predicted_nutrition - test_nutrition), axis=0)
        nutrition_mape = np.mean(
            np.abs((predicted_nutrition - test_nutrition) / (test_nutrition + 1e-8)) * 100,
            axis=0
        )
        
        # High confidence predictions
        high_conf_predictions = [p for p in results['predictions'] if p['high_confidence']]
        high_conf_accuracy = 0.0
        if high_conf_predictions:
            high_conf_classes = [p['predicted_class_index'] for p in high_conf_predictions]
            high_conf_labels = test_labels[:len(high_conf_classes)]
            high_conf_accuracy = np.mean(np.array(high_conf_classes) == high_conf_labels)
        
        evaluation_results = {
            'classification_accuracy': float(classification_accuracy),
            'high_confidence_accuracy': float(high_conf_accuracy),
            'high_confidence_ratio': len(high_conf_predictions) / len(test_images),
            'nutrition_mae': {
                'calories': float(nutrition_mae[0]),
                'protein': float(nutrition_mae[1]),
                'fat': float(nutrition_mae[2]),
                'carbs': float(nutrition_mae[3])
            },
            'nutrition_mape': {
                'calories': float(nutrition_mape[0]),
                'protein': float(nutrition_mape[1]),
                'fat': float(nutrition_mape[2]),
                'carbs': float(nutrition_mape[3])
            }
        }
        
        return evaluation_results


# Example usage
if __name__ == "__main__":
    # Create ensemble model
    ensemble = EnsembleModel(
        num_classes=101,
        confidence_threshold=0.7
    )
    
    # Create dummy test data
    test_images = np.random.random((5, 224, 224, 3))
    class_names = [f"food_class_{i}" for i in range(101)]
    
    # Make predictions
    results = ensemble.predict(test_images, class_names)
    print("Ensemble predictions completed!")
    print(f"Processed {results['batch_summary']['total_images']} images")
    print(f"Average confidence: {results['batch_summary']['average_confidence']:.3f}")
