"""Model modules for DemoCal."""

from .yolo_detector import YOLOFoodDetector

# TensorFlow-based models are commented out since we're using YOLOv8
# from .classification import FoodClassifier, create_classification_model
# from .regression import NutritionRegressor, create_nutrition_model
# from .ensemble import EnsembleModel

__all__ = [
    'YOLOFoodDetector'
    # 'FoodClassifier',
    # 'create_classification_model',
    # 'NutritionRegressor',
    # 'create_nutrition_model',
    # 'EnsembleModel'
]
