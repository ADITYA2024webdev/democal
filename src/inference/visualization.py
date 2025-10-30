"""
Visualization utilities for food detection and labeling.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Tuple, Optional
import io


class FoodDetectionVisualizer:
    """Visualize food detection results with labels and bounding boxes."""
    
    def __init__(self):
        """Initialize visualizer with color palette."""
        # Color palette for different food items (BGR format for OpenCV)
        self.colors = [
            (255, 99, 71),    # Tomato
            (60, 179, 113),   # Medium Sea Green
            (255, 165, 0),    # Orange
            (147, 112, 219),  # Medium Purple
            (255, 20, 147),   # Deep Pink
            (0, 191, 255),    # Deep Sky Blue
            (255, 215, 0),    # Gold
            (50, 205, 50),    # Lime Green
            (255, 105, 180),  # Hot Pink
            (64, 224, 208),   # Turquoise
        ]
        
    def draw_detections(self, 
                       image: np.ndarray, 
                       detections: List[Dict],
                       show_confidence: bool = True,
                       show_labels: bool = True,
                       thickness: int = 3) -> np.ndarray:
        """
        Draw bounding boxes and labels on image.
        
        Args:
            image: Input image (RGB format)
            detections: List of detection dictionaries
            show_confidence: Whether to show confidence scores
            show_labels: Whether to show class labels
            thickness: Line thickness for bounding boxes
            
        Returns:
            Image with visualizations
        """
        # Create a copy to avoid modifying original
        vis_image = image.copy()
        
        # Convert to BGR for OpenCV operations
        if len(vis_image.shape) == 3 and vis_image.shape[2] == 3:
            vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
        else:
            vis_image_bgr = vis_image
        
        for idx, detection in enumerate(detections):
            # Get detection info
            bbox = detection['bbox']  # [x1, y1, x2, y2]
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Get color for this detection
            color = self.colors[idx % len(self.colors)]
            
            # Draw bounding box
            x1, y1, x2, y2 = bbox
            cv2.rectangle(vis_image_bgr, (x1, y1), (x2, y2), color, thickness)
            
            # Prepare label text
            if show_labels:
                if show_confidence:
                    label = f"{class_name}: {confidence:.2f}"
                else:
                    label = class_name
                
                # Calculate label size
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                font_thickness = 2
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, font, font_scale, font_thickness
                )
                
                # Draw label background
                label_y1 = max(y1 - label_height - 10, 0)
                label_y2 = y1
                cv2.rectangle(
                    vis_image_bgr,
                    (x1, label_y1),
                    (x1 + label_width + 10, label_y2),
                    color,
                    -1  # Filled rectangle
                )
                
                # Draw label text
                cv2.putText(
                    vis_image_bgr,
                    label,
                    (x1 + 5, y1 - 5),
                    font,
                    font_scale,
                    (255, 255, 255),  # White text
                    font_thickness,
                    cv2.LINE_AA
                )
        
        # Convert back to RGB
        vis_image_rgb = cv2.cvtColor(vis_image_bgr, cv2.COLOR_BGR2RGB)
        
        return vis_image_rgb
    
    def create_detection_summary(self, detections: List[Dict]) -> str:
        """
        Create a text summary of detections.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Formatted summary string
        """
        if not detections:
            return "No food items detected"
        
        summary_lines = [f"**Detected {len(detections)} food item(s):**\n"]
        
        for idx, detection in enumerate(detections, 1):
            class_name = detection['class_name'].replace('_', ' ').title()
            confidence = detection['confidence']
            
            # Confidence indicator
            if confidence > 0.8:
                indicator = "🟢"
            elif confidence > 0.6:
                indicator = "🟡"
            else:
                indicator = "🔴"
            
            summary_lines.append(
                f"{idx}. {indicator} **{class_name}** - {confidence:.1%} confidence"
            )
        
        return "\n".join(summary_lines)
    
    def create_side_by_side_view(self,
                                 original_image: np.ndarray,
                                 annotated_image: np.ndarray) -> np.ndarray:
        """
        Create side-by-side comparison of original and annotated images.
        
        Args:
            original_image: Original image
            annotated_image: Image with annotations
            
        Returns:
            Combined image
        """
        # Ensure both images have the same height
        h1, w1 = original_image.shape[:2]
        h2, w2 = annotated_image.shape[:2]
        
        if h1 != h2:
            # Resize to match heights
            target_height = min(h1, h2)
            original_image = cv2.resize(original_image, 
                                       (int(w1 * target_height / h1), target_height))
            annotated_image = cv2.resize(annotated_image,
                                        (int(w2 * target_height / h2), target_height))
        
        # Concatenate horizontally
        combined = np.hstack([original_image, annotated_image])
        
        return combined
    
    def draw_detection_grid(self,
                           image: np.ndarray,
                           detections: List[Dict],
                           grid_size: Tuple[int, int] = (3, 3)) -> np.ndarray:
        """
        Draw a grid showing individual detected food items.
        
        Args:
            image: Input image
            detections: List of detections
            grid_size: (rows, cols) for grid layout
            
        Returns:
            Grid image with cropped detections
        """
        if not detections:
            return image
        
        crops = []
        for detection in detections[:grid_size[0] * grid_size[1]]:
            x1, y1, x2, y2 = detection['bbox']
            crop = image[y1:y2, x1:x2]
            
            # Resize crop to standard size
            crop_resized = cv2.resize(crop, (200, 200))
            
            # Add label
            class_name = detection['class_name'].replace('_', ' ').title()
            cv2.putText(
                crop_resized,
                class_name,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            
            crops.append(crop_resized)
        
        # Create grid
        rows = []
        for i in range(0, len(crops), grid_size[1]):
            row_crops = crops[i:i + grid_size[1]]
            # Pad row if needed
            while len(row_crops) < grid_size[1]:
                row_crops.append(np.zeros((200, 200, 3), dtype=np.uint8))
            row = np.hstack(row_crops)
            rows.append(row)
        
        if rows:
            grid = np.vstack(rows)
            return grid
        else:
            return image
    
    def create_nutrition_overlay(self,
                                image: np.ndarray,
                                nutrition_info: Dict,
                                position: str = 'top-right') -> np.ndarray:
        """
        Overlay nutrition information on image.
        
        Args:
            image: Input image
            nutrition_info: Dictionary with nutrition data
            position: Position for overlay ('top-right', 'top-left', 'bottom-right', 'bottom-left')
            
        Returns:
            Image with nutrition overlay
        """
        vis_image = image.copy()
        h, w = vis_image.shape[:2]
        
        # Create overlay text
        overlay_lines = [
            f"Calories: {nutrition_info.get('calories', 0):.0f} kcal",
            f"Protein: {nutrition_info.get('protein', 0):.1f}g",
            f"Fat: {nutrition_info.get('fat', 0):.1f}g",
            f"Carbs: {nutrition_info.get('carbs', 0):.1f}g"
        ]
        
        # Calculate overlay size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        line_height = 30
        padding = 15
        
        max_width = max([cv2.getTextSize(line, font, font_scale, font_thickness)[0][0] 
                        for line in overlay_lines])
        overlay_height = len(overlay_lines) * line_height + 2 * padding
        overlay_width = max_width + 2 * padding
        
        # Determine position
        if position == 'top-right':
            x, y = w - overlay_width - 10, 10
        elif position == 'top-left':
            x, y = 10, 10
        elif position == 'bottom-right':
            x, y = w - overlay_width - 10, h - overlay_height - 10
        else:  # bottom-left
            x, y = 10, h - overlay_height - 10
        
        # Draw semi-transparent background
        overlay = vis_image.copy()
        cv2.rectangle(overlay, (x, y), (x + overlay_width, y + overlay_height),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, vis_image, 0.3, 0, vis_image)
        
        # Draw text
        for i, line in enumerate(overlay_lines):
            text_y = y + padding + (i + 1) * line_height - 5
            cv2.putText(vis_image, line, (x + padding, text_y),
                       font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
        
        return vis_image

