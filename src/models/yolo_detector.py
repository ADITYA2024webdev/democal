"""
YOLOv8-based food detection and classification for DemoCal.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import logging
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path


class YOLOFoodDetector:
    """YOLOv8-based food detection and classification."""
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 confidence_threshold: float = 0.25,
                 iou_threshold: float = 0.45):
        """
        Initialize YOLO food detector.
        
        Args:
            model_path: Path to custom trained YOLO model (optional)
            confidence_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
        """
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.logger = logging.getLogger(__name__)
        
        # Load YOLO model
        self.model = self._load_model(model_path)
        
        # Food class mappings (can be customized based on your training)
        self.food_classes = self._get_food_classes()
        
        self.logger.info(f"YOLOv8 Food Detector initialized with {len(self.food_classes)} food classes")
    
    def _load_model(self, model_path: Optional[str]) -> YOLO:
        """Load YOLO model."""
        try:
            if model_path and Path(model_path).exists():
                # Load custom trained model
                model = YOLO(model_path)
                self.logger.info(f"Loaded custom YOLO model from {model_path}")
            else:
                # Load pre-trained YOLOv8 model
                model = YOLO('yolov8n.pt')  # nano version for speed
                self.logger.info("Loaded pre-trained YOLOv8n model")
            
            return model
        except Exception as e:
            self.logger.error(f"Error loading YOLO model: {e}")
            # Fallback to nano model
            return YOLO('yolov8n.pt')
    
    def _get_food_classes(self) -> Dict[int, str]:
        """
        Get food class mappings.
        This should be customized based on your trained model.
        For now, using common food items that might be detected.
        """
        # Common food items that might be detected by general YOLO models
        # In practice, you'd train a custom model with specific food classes
        food_classes = {
            0: "apple",
            1: "banana", 
            2: "orange",
            3: "sandwich",
            4: "pizza",
            5: "cake",
            6: "donut",
            7: "hot_dog",
            8: "hamburger",
            9: "french_fries",
            10: "bread",
            11: "egg",
            12: "carrot",
            13: "broccoli",
            14: "chicken",
            15: "fish",
            16: "rice",
            17: "pasta",
            18: "salad",
            19: "soup",
            # Add Indian foods
            20: "biryani",
            21: "dal_tadka",
            22: "roti",
            23: "naan",
            24: "samosa",
            25: "dosa",
            26: "idli",
            27: "curry",
            28: "paneer",
            29: "chole"
        }
        return food_classes
    
    def detect_food(self, 
                   image: Union[str, np.ndarray, Image.Image],
                   return_crops: bool = False) -> Dict:
        """
        Detect food items in an image.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            return_crops: Whether to return cropped food regions
            
        Returns:
            Dictionary containing detection results
        """
        try:
            # Preprocess image
            processed_image = self._preprocess_image(image)
            
            # Run YOLO detection
            results = self.model(
                processed_image,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                verbose=False
            )
            
            # Process results
            detections = self._process_results(results[0], processed_image, return_crops)
            
            return {
                'success': True,
                'detections': detections,
                'total_detections': len(detections),
                'image_shape': processed_image.shape if isinstance(processed_image, np.ndarray) else None
            }
            
        except Exception as e:
            self.logger.error(f"Error in food detection: {e}")
            return {
                'success': False,
                'error': str(e),
                'detections': [],
                'total_detections': 0
            }
    
    def _preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """Preprocess image for YOLO detection."""
        if isinstance(image, str):
            # Load from file path
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            # Convert PIL to numpy
            image = np.array(image)
        elif isinstance(image, np.ndarray):
            # Already numpy array
            if len(image.shape) == 3 and image.shape[2] == 3:
                # Assume RGB format
                pass
            else:
                raise ValueError("Invalid image format")
        else:
            raise ValueError("Unsupported image type")
        
        return image
    
    def _process_results(self, 
                        results, 
                        image: np.ndarray, 
                        return_crops: bool = False) -> List[Dict]:
        """Process YOLO detection results."""
        detections = []
        
        if results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confidences = results.boxes.conf.cpu().numpy()
            class_ids = results.boxes.cls.cpu().numpy().astype(int)
            
            for i, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                x1, y1, x2, y2 = box.astype(int)
                
                # Get class name (map to food if possible)
                class_name = self._map_class_to_food(class_id, results.names.get(class_id, f"class_{class_id}"))
                
                detection = {
                    'id': i,
                    'class_id': int(class_id),
                    'class_name': class_name,
                    'confidence': float(conf),
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'bbox_normalized': [
                        x1 / image.shape[1], y1 / image.shape[0],
                        x2 / image.shape[1], y2 / image.shape[0]
                    ],
                    'area': int((x2 - x1) * (y2 - y1)),
                    'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                }
                
                # Add cropped image if requested
                if return_crops:
                    crop = image[y1:y2, x1:x2]
                    detection['crop'] = crop
                
                detections.append(detection)
        
        # Sort by confidence
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detections
    
    def _map_class_to_food(self, class_id: int, original_name: str) -> str:
        """Map YOLO class to food name."""
        # Check if we have a custom food mapping
        if class_id in self.food_classes:
            return self.food_classes[class_id]
        
        # Try to map common COCO classes to food
        food_mappings = {
            'person': 'unknown_food',
            'bicycle': 'unknown_food',
            'car': 'unknown_food',
            'motorcycle': 'unknown_food',
            'airplane': 'unknown_food',
            'bus': 'unknown_food',
            'train': 'unknown_food',
            'truck': 'unknown_food',
            'boat': 'unknown_food',
            'traffic light': 'unknown_food',
            'fire hydrant': 'unknown_food',
            'stop sign': 'unknown_food',
            'parking meter': 'unknown_food',
            'bench': 'unknown_food',
            'bird': 'unknown_food',
            'cat': 'unknown_food',
            'dog': 'unknown_food',
            'horse': 'unknown_food',
            'sheep': 'unknown_food',
            'cow': 'unknown_food',
            'elephant': 'unknown_food',
            'bear': 'unknown_food',
            'zebra': 'unknown_food',
            'giraffe': 'unknown_food',
            'backpack': 'unknown_food',
            'umbrella': 'unknown_food',
            'handbag': 'unknown_food',
            'tie': 'unknown_food',
            'suitcase': 'unknown_food',
            'frisbee': 'unknown_food',
            'skis': 'unknown_food',
            'snowboard': 'unknown_food',
            'sports ball': 'unknown_food',
            'kite': 'unknown_food',
            'baseball bat': 'unknown_food',
            'baseball glove': 'unknown_food',
            'skateboard': 'unknown_food',
            'surfboard': 'unknown_food',
            'tennis racket': 'unknown_food',
            'bottle': 'beverage',
            'wine glass': 'beverage',
            'cup': 'beverage',
            'fork': 'utensil',
            'knife': 'utensil',
            'spoon': 'utensil',
            'bowl': 'dish',
            'banana': 'banana',
            'apple': 'apple',
            'sandwich': 'sandwich',
            'orange': 'orange',
            'broccoli': 'broccoli',
            'carrot': 'carrot',
            'hot dog': 'hot_dog',
            'pizza': 'pizza',
            'donut': 'donut',
            'cake': 'cake'
        }
        
        return food_mappings.get(original_name.lower(), original_name.lower())
    
    def get_best_detection(self, detections: List[Dict]) -> Optional[Dict]:
        """Get the best (highest confidence) food detection."""
        food_detections = [d for d in detections if not d['class_name'].startswith('unknown')]
        
        if food_detections:
            return food_detections[0]  # Already sorted by confidence
        elif detections:
            return detections[0]  # Return best detection even if not food
        else:
            return None
    
    def estimate_portion_size(self, detection: Dict, image_shape: Tuple[int, int]) -> float:
        """
        Estimate portion size based on bounding box area.
        This is a simple heuristic - in practice, you'd want more sophisticated methods.
        
        Args:
            detection: Detection dictionary
            image_shape: (height, width) of the image
            
        Returns:
            Estimated weight in grams
        """
        # Calculate relative area
        bbox_area = detection['area']
        image_area = image_shape[0] * image_shape[1]
        relative_area = bbox_area / image_area
        
        # Simple heuristic mapping (can be improved with training data)
        if relative_area > 0.5:
            # Large portion
            base_weight = 200
        elif relative_area > 0.2:
            # Medium portion
            base_weight = 150
        elif relative_area > 0.1:
            # Small portion
            base_weight = 100
        else:
            # Very small portion
            base_weight = 50
        
        # Adjust based on food type (some foods are denser than others)
        food_density_multipliers = {
            'apple': 0.8,
            'banana': 0.7,
            'pizza': 1.2,
            'cake': 1.1,
            'bread': 0.6,
            'rice': 1.0,
            'biryani': 1.1,
            'dal_tadka': 0.9,
            'samosa': 1.3
        }
        
        multiplier = food_density_multipliers.get(detection['class_name'], 1.0)
        estimated_weight = base_weight * multiplier
        
        return max(10, min(500, estimated_weight))  # Clamp between 10g and 500g
    
    def visualize_detections(self, 
                           image: np.ndarray, 
                           detections: List[Dict],
                           save_path: Optional[str] = None) -> np.ndarray:
        """
        Visualize detections on image.
        
        Args:
            image: Input image
            detections: List of detections
            save_path: Optional path to save the visualization
            
        Returns:
            Image with visualizations
        """
        vis_image = image.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            conf = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            color = (0, 255, 0) if not class_name.startswith('unknown') else (255, 0, 0)
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{class_name}: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(vis_image, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        
        return vis_image


# Example usage and testing
if __name__ == "__main__":
    # Initialize detector
    detector = YOLOFoodDetector()
    
    # Test with a sample image (you would provide a real image path)
    print("YOLOv8 Food Detector initialized successfully!")
    print(f"Available food classes: {len(detector.food_classes)}")
    print("Ready for food detection!")
    
    # Example detection (would work with real image)
    # results = detector.detect_food("path/to/food/image.jpg")
    # print(f"Detection results: {results}")
