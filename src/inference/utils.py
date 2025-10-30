"""Inference utility functions."""

import numpy as np
import cv2
from typing import Dict, Tuple


def preprocess_image(image: np.ndarray, target_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """Preprocess image for model input."""
    image = cv2.resize(image, target_size)
    image = image.astype(np.float32) / 255.0
    return image


def postprocess_predictions(predictions: Dict) -> Dict:
    """Postprocess model predictions for API response."""
    # Round values for presentation
    if 'nutrition' in predictions:
        for key in predictions['nutrition']:
            predictions['nutrition'][key] = float(round(predictions['nutrition'][key], 2))
    
    if 'portion_nutrition' in predictions:
        for key in predictions['portion_nutrition']:
            predictions['portion_nutrition'][key] = float(round(predictions['portion_nutrition'][key], 2))
    
    if 'top_predictions' in predictions:
        for pred in predictions['top_predictions']:
            for key in pred.get('nutrition_per_100g', {}):
                pred['nutrition_per_100g'][key] = float(round(pred['nutrition_per_100g'][key], 2))
            for key in pred.get('portion_nutrition', {}):
                pred['portion_nutrition'][key] = float(round(pred['portion_nutrition'][key], 2))
    
    return predictions
