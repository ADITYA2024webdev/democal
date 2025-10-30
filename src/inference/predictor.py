"""High-level predictor interface for DemoCal."""

import numpy as np
from typing import Dict, List, Optional, Union
from PIL import Image

from .pipeline import InferencePipeline


class FoodPredictor:
    """High-level API for food prediction and nutrition estimation."""
    
    def __init__(self,
                 yolo_model_path: Optional[str] = None,
                 nutrition_model_path: Optional[str] = None,
                 class_names_path: Optional[str] = None):
        """
        Initialize predictor with YOLOv8.

        Args:
            yolo_model_path: Path to YOLO model (optional, uses pre-trained if None)
            nutrition_model_path: Path to nutrition model (not used with YOLO)
            class_names_path: Path to class names JSON file
        """
        self.pipeline = InferencePipeline(
            yolo_model_path,
            nutrition_model_path,
            class_names_path=class_names_path
        )
    
    def predict(self, 
                image: Union[str, np.ndarray, Image.Image],
                portion_weight: float = 100.0,
                top_k: int = 1) -> Dict:
        """
        Predict nutrition from a single image.
        
        Args:
            image: Input image
            portion_weight: Portion weight in grams
            top_k: Number of top predictions to return
            
        Returns:
            Prediction results
        """
        return self.pipeline.predict_from_image(image, portion_weight, return_top_k=top_k)
    
    def batch_predict(self,
                      images: List[Union[str, np.ndarray, Image.Image]],
                      portion_weights: Optional[List[float]] = None) -> List[Dict]:
        """
        Predict nutrition for a batch of images.
        
        Args:
            images: List of input images
            portion_weights: List of portion weights
            
        Returns:
            List of predictions
        """
        return self.pipeline.predict_batch(images, portion_weights)
    
    def search_food(self, query: str, limit: int = 10) -> List[Dict]:
        """Search food items in the database."""
        return self.pipeline.search_foods(query, limit)
    
    def get_nutrition_by_name(self, food_name: str, weight: float = 100.0) -> Dict:
        """Get nutrition info by food name."""
        return self.pipeline.get_nutrition_info(food_name, weight)
