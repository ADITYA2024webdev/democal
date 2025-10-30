"""Unified inference pipeline for food classification and nutrition estimation."""

import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import logging
import json

from ..models.yolo_detector import YOLOFoodDetector
from ..data.preprocessing_yolo import ImagePreprocessor
from ..data.nutrition_db import NutritionDatabase
from ..utils.config import Config


class InferencePipeline:
    """Complete inference pipeline for food analysis."""
    
    def __init__(self,
                 yolo_model_path: Optional[str] = None,
                 nutrition_model_path: Optional[str] = None,
                 config: Optional[Config] = None,
                 class_names_path: Optional[str] = None):
        """
        Initialize inference pipeline.

        Args:
            yolo_model_path: Path to YOLO model (optional, uses pre-trained if None)
            nutrition_model_path: Path to nutrition model (not used with YOLO)
            config: Configuration object
            class_names_path: Path to class names JSON file
        """
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Configuration (set before loading models)
        self.confidence_threshold = 0.25  # Lower for YOLO
        self.max_predictions = 5

        # Initialize components
        self.preprocessor = ImagePreprocessor()
        self.nutrition_db = NutritionDatabase()
        self.yolo_detector = None
        self.class_names = []

        # Load models and class names
        self._load_models(yolo_model_path)
        self._load_class_names(class_names_path)

        if config:
            inference_config = config.get('inference', {})
            self.confidence_threshold = inference_config.get('confidence_threshold', 0.25)
            self.max_predictions = inference_config.get('max_predictions', 5)
    
    def _load_models(self, yolo_model_path: Optional[str]) -> None:
        """Load the YOLO detector."""
        try:
            self.yolo_detector = YOLOFoodDetector(
                model_path=yolo_model_path,
                confidence_threshold=self.confidence_threshold,
                iou_threshold=0.45
            )
            self.logger.info("YOLO food detector loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading YOLO model: {e}")
            # Create default detector for demo purposes
            self.yolo_detector = YOLOFoodDetector()
            self.logger.warning("Using default YOLO model - train custom model for better performance")
    
    def _load_class_names(self, class_names_path: Optional[str]) -> None:
        """Load class names from file."""
        if class_names_path and Path(class_names_path).exists():
            try:
                with open(class_names_path, 'r') as f:
                    self.class_names = json.load(f)
                self.logger.info(f"Loaded {len(self.class_names)} class names")
            except Exception as e:
                self.logger.error(f"Error loading class names: {e}")
        
        # Use default class names if not loaded
        if not self.class_names:
            self.class_names = [f"food_class_{i}" for i in range(101)]  # Food-101 default
    
    def predict_from_image(self,
                          image: Union[str, np.ndarray, Image.Image],
                          portion_weight: float = 100.0,
                          return_top_k: int = 1) -> Dict:
        """
        Predict food class and nutrition from image using YOLO.

        Args:
            image: Input image (path, numpy array, or PIL Image)
            portion_weight: Weight of the portion in grams
            return_top_k: Number of top predictions to return

        Returns:
            Prediction results dictionary
        """
        try:
            # Use YOLO for food detection
            detection_results = self.yolo_detector.detect_food(image, return_crops=False)

            if not detection_results['success']:
                return self._create_error_response(detection_results.get('error', 'Detection failed'))

            detections = detection_results['detections']

            if not detections:
                return self._create_error_response("No food detected in image")

            # Get best detection or top-k detections
            if return_top_k == 1:
                best_detection = self.yolo_detector.get_best_detection(detections)
                if best_detection:
                    prediction = self._format_yolo_prediction(best_detection, portion_weight, detection_results['image_shape'])
                else:
                    return self._create_error_response("No valid food detection found")
            else:
                # Return top-k detections
                top_detections = detections[:return_top_k]
                prediction = self._format_multiple_yolo_predictions(top_detections, portion_weight, detection_results['image_shape'])

            # Add additional information
            prediction['pipeline_info'] = {
                'confidence_threshold': self.confidence_threshold,
                'portion_weight': portion_weight,
                'model_status': 'loaded' if self.yolo_detector else 'default',
                'detection_method': 'yolo_v8',
                'total_detections': len(detections)
            }

            # Add all detections for visualization
            prediction['detections'] = detections

            return prediction

        except Exception as e:
            self.logger.error(f"Prediction error: {e}")
            return self._create_error_response(str(e))
    
    def predict_batch(self, 
                     images: List[Union[str, np.ndarray, Image.Image]],
                     portion_weights: Optional[List[float]] = None) -> List[Dict]:
        """
        Predict food classes and nutrition for multiple images.
        
        Args:
            images: List of input images
            portion_weights: List of portion weights (defaults to 100g each)
            
        Returns:
            List of prediction results
        """
        if portion_weights is None:
            portion_weights = [100.0] * len(images)
        
        results = []
        for i, (image, weight) in enumerate(zip(images, portion_weights)):
            try:
                result = self.predict_from_image(image, weight)
                result['batch_index'] = i
                results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing image {i}: {e}")
                results.append(self._create_error_response(str(e), batch_index=i))
        
        return results
    
    def _preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """Preprocess image for model input."""
        # Load image if path is provided
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                raise ValueError(f"Could not load image from {image}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image)

        # For YOLO, we don't need heavy preprocessing
        # Just ensure it's in the right format
        return image

    def _format_yolo_prediction(self, detection: Dict, portion_weight: float, image_shape: tuple) -> Dict:
        """Format single YOLO detection as prediction."""
        food_name = detection['class_name']
        confidence = detection['confidence']

        # Estimate portion weight if not provided or use detection-based estimation
        if portion_weight == 100.0:  # Default value, try to estimate
            estimated_weight = self.yolo_detector.estimate_portion_size(detection, image_shape[:2])
            portion_weight = estimated_weight

        # Get nutrition information
        nutrition_info = self.nutrition_db.calculate_nutrition(food_name, portion_weight)

        if nutrition_info:
            nutrition_per_100g = {
                'calories_per_100g': nutrition_info['calories'] * (100.0 / portion_weight),
                'protein_per_100g': nutrition_info['protein'] * (100.0 / portion_weight),
                'fat_per_100g': nutrition_info['fat'] * (100.0 / portion_weight),
                'carbs_per_100g': nutrition_info['carbs'] * (100.0 / portion_weight)
            }
            portion_nutrition = {
                'weight_grams': portion_weight,
                'calories': nutrition_info['calories'],
                'protein': nutrition_info['protein'],
                'fat': nutrition_info['fat'],
                'carbs': nutrition_info['carbs']
            }
        else:
            # Default nutrition values if not found in database
            nutrition_per_100g = {
                'calories_per_100g': 200.0,
                'protein_per_100g': 10.0,
                'fat_per_100g': 8.0,
                'carbs_per_100g': 25.0
            }
            factor = portion_weight / 100.0
            portion_nutrition = {
                'weight_grams': portion_weight,
                'calories': nutrition_per_100g['calories_per_100g'] * factor,
                'protein': nutrition_per_100g['protein_per_100g'] * factor,
                'fat': nutrition_per_100g['fat_per_100g'] * factor,
                'carbs': nutrition_per_100g['carbs_per_100g'] * factor
            }

        return {
            'predicted_class_name': food_name,
            'confidence': confidence,
            'nutrition_per_100g': nutrition_per_100g,
            'portion_nutrition': portion_nutrition,
            'detection_info': {
                'bbox': detection['bbox'],
                'area': detection['area'],
                'center': detection['center'],
                'estimated_weight': portion_weight
            },
            'high_confidence': confidence >= self.confidence_threshold
        }

    def _format_multiple_yolo_predictions(self, detections: List[Dict], portion_weight: float, image_shape: tuple) -> Dict:
        """Format multiple YOLO detections as top-k predictions."""
        formatted_predictions = []

        for detection in detections:
            # For multiple detections, estimate individual weights
            estimated_weight = self.yolo_detector.estimate_portion_size(detection, image_shape[:2])
            pred = self._format_yolo_prediction(detection, estimated_weight, image_shape)
            formatted_predictions.append(pred)

        return {
            'top_predictions': formatted_predictions,
            'best_prediction': formatted_predictions[0] if formatted_predictions else None,
            'prediction_count': len(formatted_predictions),
            'total_estimated_weight': sum(p['portion_nutrition']['weight_grams'] for p in formatted_predictions),
            'detections': detections  # Include raw detections for visualization
        }
    
    def _format_top_predictions(self, top_predictions: List[Dict], portion_weight: float) -> Dict:
        """Format top-k predictions."""
        formatted_predictions = []
        
        for pred in top_predictions:
            # Calculate portion nutrition
            nutrition_per_100g = pred['nutrition']
            factor = portion_weight / 100.0
            
            portion_nutrition = {
                'weight_grams': portion_weight,
                'calories': nutrition_per_100g['calories_per_100g'] * factor,
                'protein': nutrition_per_100g['protein_per_100g'] * factor,
                'fat': nutrition_per_100g['fat_per_100g'] * factor,
                'carbs': nutrition_per_100g['carbs_per_100g'] * factor
            }
            
            formatted_pred = {
                'class_index': pred['class_index'],
                'class_name': pred.get('class_name', f"class_{pred['class_index']}"),
                'confidence': pred['confidence'],
                'nutrition_per_100g': nutrition_per_100g,
                'portion_nutrition': portion_nutrition,
                'high_confidence': pred['confidence'] >= self.confidence_threshold
            }
            
            formatted_predictions.append(formatted_pred)
        
        return {
            'top_predictions': formatted_predictions,
            'best_prediction': formatted_predictions[0] if formatted_predictions else None,
            'prediction_count': len(formatted_predictions)
        }
    
    def _create_error_response(self, error_message: str, batch_index: Optional[int] = None) -> Dict:
        """Create error response."""
        response = {
            'error': True,
            'error_message': error_message,
            'predicted_class_name': 'unknown',
            'confidence': 0.0,
            'nutrition': {
                'calories_per_100g': 0.0,
                'protein_per_100g': 0.0,
                'fat_per_100g': 0.0,
                'carbs_per_100g': 0.0
            }
        }
        
        if batch_index is not None:
            response['batch_index'] = batch_index
        
        return response
    
    def get_nutrition_info(self, food_name: str, weight: float = 100.0) -> Optional[Dict]:
        """
        Get nutrition information for a specific food.
        
        Args:
            food_name: Name of the food
            weight: Weight in grams
            
        Returns:
            Nutrition information or None if not found
        """
        return self.nutrition_db.calculate_nutrition(food_name, weight)
    
    def search_foods(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Search for foods in the nutrition database.
        
        Args:
            query: Search query
            limit: Maximum number of results
            
        Returns:
            List of matching foods
        """
        return self.nutrition_db.search_foods(query, limit)
    
    def analyze_image_detailed(self, 
                              image: Union[str, np.ndarray, Image.Image],
                              portion_weight: float = 100.0) -> Dict:
        """
        Perform detailed analysis of food image.
        
        Args:
            image: Input image
            portion_weight: Weight of the portion in grams
            
        Returns:
            Detailed analysis results
        """
        # Get top predictions
        top_predictions = self.predict_from_image(image, portion_weight, return_top_k=5)
        
        # Add image analysis
        processed_image = self._preprocess_image(image)
        
        analysis = {
            'predictions': top_predictions,
            'image_analysis': {
                'image_shape': processed_image.shape,
                'image_quality': self._assess_image_quality(processed_image),
                'preprocessing_applied': True
            },
            'nutrition_summary': self._create_nutrition_summary(top_predictions),
            'recommendations': self._generate_recommendations(top_predictions)
        }
        
        return analysis
    
    def _assess_image_quality(self, image: np.ndarray) -> Dict:
        """Assess image quality metrics."""
        # Simple quality metrics
        brightness = np.mean(image)
        contrast = np.std(image)
        
        return {
            'brightness': float(brightness),
            'contrast': float(contrast),
            'quality_score': min(1.0, (brightness / 255.0 + contrast / 128.0) / 2.0)
        }
    
    def _create_nutrition_summary(self, predictions: Dict) -> Dict:
        """Create nutrition summary from predictions."""
        if 'best_prediction' in predictions and predictions['best_prediction']:
            nutrition = predictions['best_prediction']['portion_nutrition']
            
            return {
                'total_calories': nutrition['calories'],
                'macronutrients': {
                    'protein_calories': nutrition['protein'] * 4,  # 4 cal/g
                    'fat_calories': nutrition['fat'] * 9,          # 9 cal/g
                    'carb_calories': nutrition['carbs'] * 4        # 4 cal/g
                },
                'macronutrient_percentages': self._calculate_macro_percentages(nutrition)
            }
        
        return {}
    
    def _calculate_macro_percentages(self, nutrition: Dict) -> Dict:
        """Calculate macronutrient percentages."""
        protein_cal = nutrition['protein'] * 4
        fat_cal = nutrition['fat'] * 9
        carb_cal = nutrition['carbs'] * 4
        total_cal = protein_cal + fat_cal + carb_cal
        
        if total_cal > 0:
            return {
                'protein_percent': (protein_cal / total_cal) * 100,
                'fat_percent': (fat_cal / total_cal) * 100,
                'carb_percent': (carb_cal / total_cal) * 100
            }
        
        return {'protein_percent': 0, 'fat_percent': 0, 'carb_percent': 0}
    
    def _generate_recommendations(self, predictions: Dict) -> List[str]:
        """Generate dietary recommendations."""
        recommendations = []
        
        if 'best_prediction' in predictions and predictions['best_prediction']:
            confidence = predictions['best_prediction']['confidence']
            nutrition = predictions['best_prediction']['portion_nutrition']
            
            if confidence < self.confidence_threshold:
                recommendations.append("Low confidence prediction - consider taking a clearer photo")
            
            if nutrition['calories'] > 400:
                recommendations.append("High calorie food - consider portion control")
            
            if nutrition['protein'] > 20:
                recommendations.append("Good protein source")
            
            if nutrition['fat'] > 15:
                recommendations.append("High fat content - consume in moderation")
        
        return recommendations


# Example usage
if __name__ == "__main__":
    # Create inference pipeline
    pipeline = InferencePipeline()
    
    # Test with dummy image
    dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Make prediction
    result = pipeline.predict_from_image(dummy_image, portion_weight=150.0)
    print("Inference pipeline test completed!")
    print(f"Predicted class: {result.get('predicted_class_name', 'unknown')}")
    print(f"Confidence: {result.get('confidence', 0.0):.3f}")
