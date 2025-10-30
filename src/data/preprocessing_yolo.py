"""Simplified image preprocessing for YOLOv8 integration."""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, List, Optional, Union


class ImagePreprocessor:
    """Simplified image preprocessing utilities for YOLO-based food detection."""
    
    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        """
        Initialize image preprocessor.
        
        Args:
            target_size: Target image size (height, width) - YOLO default is 640x640
        """
        self.target_size = target_size
        self.mean = np.array([0.485, 0.456, 0.406])  # ImageNet means
        self.std = np.array([0.229, 0.224, 0.225])   # ImageNet stds
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for YOLO model.
        
        Args:
            image: Input image as numpy array (H, W, C) in RGB format
            
        Returns:
            Preprocessed image
        """
        # For YOLO, we typically don't need heavy preprocessing
        # YOLO handles most preprocessing internally
        
        # Ensure image is in correct format
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image.shape}")
        
        # Convert to float32 and normalize to [0, 1]
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        
        return image
    
    def resize_image(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Resize image to target size.
        
        Args:
            image: Input image
            target_size: Target size (height, width), uses default if None
            
        Returns:
            Resized image
        """
        if target_size is None:
            target_size = self.target_size
        
        return cv2.resize(image, (target_size[1], target_size[0]))
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image using ImageNet statistics.
        
        Args:
            image: Input image in range [0, 1]
            
        Returns:
            Normalized image
        """
        # Normalize using ImageNet statistics
        normalized = (image - self.mean) / self.std
        return normalized
    
    def denormalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Denormalize image back to [0, 1] range.
        
        Args:
            image: Normalized image
            
        Returns:
            Denormalized image
        """
        denormalized = (image * self.std) + self.mean
        return np.clip(denormalized, 0, 1)
    
    def load_and_preprocess(self, image_path: str) -> np.ndarray:
        """
        Load and preprocess image from file.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        return self.preprocess_image(image)
    
    def preprocess_pil_image(self, pil_image: Image.Image) -> np.ndarray:
        """
        Preprocess PIL Image.
        
        Args:
            pil_image: PIL Image object
            
        Returns:
            Preprocessed image as numpy array
        """
        # Convert to numpy array
        image = np.array(pil_image)
        
        # Ensure RGB format
        if len(image.shape) == 2:
            # Grayscale to RGB
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            # RGBA to RGB
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        return self.preprocess_image(image)
    
    def batch_preprocess(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Preprocess a batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            Batch of preprocessed images
        """
        processed_images = []
        
        for image in images:
            processed = self.preprocess_image(image)
            processed_images.append(processed)
        
        return np.array(processed_images)
    
    def augment_image(self, image: np.ndarray, 
                     brightness_range: Tuple[float, float] = (0.8, 1.2),
                     contrast_range: Tuple[float, float] = (0.8, 1.2)) -> np.ndarray:
        """
        Apply simple augmentations to image.
        
        Args:
            image: Input image
            brightness_range: Range for brightness adjustment
            contrast_range: Range for contrast adjustment
            
        Returns:
            Augmented image
        """
        # Random brightness
        brightness_factor = np.random.uniform(brightness_range[0], brightness_range[1])
        image = np.clip(image * brightness_factor, 0, 1)
        
        # Random contrast
        contrast_factor = np.random.uniform(contrast_range[0], contrast_range[1])
        mean = np.mean(image)
        image = np.clip((image - mean) * contrast_factor + mean, 0, 1)
        
        return image
    
    def crop_center(self, image: np.ndarray, crop_size: Tuple[int, int]) -> np.ndarray:
        """
        Crop center region of image.
        
        Args:
            image: Input image
            crop_size: Size of crop (height, width)
            
        Returns:
            Cropped image
        """
        h, w = image.shape[:2]
        crop_h, crop_w = crop_size
        
        start_h = (h - crop_h) // 2
        start_w = (w - crop_w) // 2
        
        return image[start_h:start_h + crop_h, start_w:start_w + crop_w]
    
    def pad_image(self, image: np.ndarray, target_size: Tuple[int, int], 
                  pad_value: float = 0.0) -> np.ndarray:
        """
        Pad image to target size.
        
        Args:
            image: Input image
            target_size: Target size (height, width)
            pad_value: Value to use for padding
            
        Returns:
            Padded image
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # Calculate padding
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        
        # Pad symmetrically
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        if len(image.shape) == 3:
            padded = np.pad(image, 
                          ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                          mode='constant', constant_values=pad_value)
        else:
            padded = np.pad(image,
                          ((pad_top, pad_bottom), (pad_left, pad_right)),
                          mode='constant', constant_values=pad_value)
        
        return padded
    
    def letterbox_resize(self, image: np.ndarray, target_size: Tuple[int, int],
                        pad_value: float = 0.5) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Resize image with letterboxing (maintains aspect ratio).
        
        Args:
            image: Input image
            target_size: Target size (height, width)
            pad_value: Value for padding
            
        Returns:
            Tuple of (resized_image, scale_factor, (pad_x, pad_y))
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # Calculate scale factor
        scale = min(target_h / h, target_w / w)
        
        # Calculate new size
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h))
        
        # Calculate padding
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        
        # Create padded image
        if len(image.shape) == 3:
            padded = np.full((target_h, target_w, image.shape[2]), pad_value, dtype=image.dtype)
            padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        else:
            padded = np.full((target_h, target_w), pad_value, dtype=image.dtype)
            padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        
        return padded, scale, (pad_x, pad_y)


# Example usage
if __name__ == "__main__":
    # Test preprocessor
    preprocessor = ImagePreprocessor()
    
    # Create test image
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"Original image shape: {test_image.shape}")
    
    # Preprocess
    processed = preprocessor.preprocess_image(test_image)
    print(f"Processed image shape: {processed.shape}")
    print(f"Processed image range: [{processed.min():.3f}, {processed.max():.3f}]")
    
    # Test letterbox resize
    letterboxed, scale, padding = preprocessor.letterbox_resize(test_image, (640, 640))
    print(f"Letterboxed shape: {letterboxed.shape}")
    print(f"Scale factor: {scale:.3f}")
    print(f"Padding: {padding}")
    
    print("Preprocessing test completed successfully!")
