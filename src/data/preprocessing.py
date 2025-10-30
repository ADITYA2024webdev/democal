"""Image preprocessing and data augmentation utilities."""

import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, List, Optional, Union
import tensorflow as tf


class ImagePreprocessor:
    """Image preprocessing utilities for food images."""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize image preprocessor.
        
        Args:
            target_size: Target image size (height, width)
        """
        self.target_size = target_size
    
    def preprocess_image(self, image: Union[np.ndarray, Image.Image, str]) -> np.ndarray:
        """
        Preprocess a single image for model inference.
        
        Args:
            image: Input image (numpy array, PIL Image, or file path)
            
        Returns:
            Preprocessed image array
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image)
        
        # Resize image
        image = cv2.resize(image, self.target_size)
        
        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        
        return image
    
    def preprocess_batch(self, images: List[Union[np.ndarray, str]]) -> np.ndarray:
        """
        Preprocess a batch of images.
        
        Args:
            images: List of images
            
        Returns:
            Batch of preprocessed images
        """
        processed_images = []
        for image in images:
            processed_image = self.preprocess_image(image)
            processed_images.append(processed_image)
        
        return np.array(processed_images)
    
    def denormalize_image(self, image: np.ndarray) -> np.ndarray:
        """
        Denormalize image for visualization.
        
        Args:
            image: Normalized image array
            
        Returns:
            Denormalized image array
        """
        return (image * 255.0).astype(np.uint8)


class DataAugmentor:
    """Data augmentation utilities for training."""
    
    def __init__(self, 
                 rotation_range: int = 20,
                 width_shift_range: float = 0.2,
                 height_shift_range: float = 0.2,
                 horizontal_flip: bool = True,
                 zoom_range: float = 0.2,
                 brightness_range: Tuple[float, float] = (0.8, 1.2)):
        """
        Initialize data augmentor.
        
        Args:
            rotation_range: Range of random rotation in degrees
            width_shift_range: Range of random horizontal shifts
            height_shift_range: Range of random vertical shifts
            horizontal_flip: Whether to apply random horizontal flips
            zoom_range: Range of random zoom
            brightness_range: Range of random brightness adjustment
        """
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range
        self.horizontal_flip = horizontal_flip
        self.zoom_range = zoom_range
        self.brightness_range = brightness_range
        
        self.train_transform = self._create_train_transform()
        self.val_transform = self._create_val_transform()
    
    def _create_train_transform(self) -> A.Compose:
        """Create training data augmentation pipeline."""
        transforms = [
            A.Rotate(limit=self.rotation_range, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=max(self.width_shift_range, self.height_shift_range),
                scale_limit=self.zoom_range,
                rotate_limit=0,
                p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=self.brightness_range,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=10,
                p=0.3
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.Blur(blur_limit=3, p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
        
        if self.horizontal_flip:
            transforms.insert(-1, A.HorizontalFlip(p=0.5))
        
        return A.Compose(transforms)
    
    def _create_val_transform(self) -> A.Compose:
        """Create validation data preprocessing pipeline."""
        return A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def augment_image(self, image: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Apply data augmentation to an image.
        
        Args:
            image: Input image array
            training: Whether to apply training augmentations
            
        Returns:
            Augmented image
        """
        transform = self.train_transform if training else self.val_transform
        augmented = transform(image=image)
        return augmented['image']


class TensorFlowDataGenerator:
    """TensorFlow data generator for food images."""
    
    def __init__(self, 
                 target_size: Tuple[int, int] = (224, 224),
                 batch_size: int = 32,
                 augment: bool = True):
        """
        Initialize TensorFlow data generator.
        
        Args:
            target_size: Target image size
            batch_size: Batch size for training
            augment: Whether to apply data augmentation
        """
        self.target_size = target_size
        self.batch_size = batch_size
        self.augment = augment
        
        if augment:
            self.datagen = tf.keras.preprocessing.image.ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                zoom_range=0.2,
                brightness_range=[0.8, 1.2],
                fill_mode='nearest'
            )
        else:
            self.datagen = tf.keras.preprocessing.image.ImageDataGenerator(
                rescale=1./255
            )
    
    def flow_from_directory(self, 
                          directory: str,
                          class_mode: str = 'categorical',
                          shuffle: bool = True) -> tf.keras.preprocessing.image.DirectoryIterator:
        """
        Create data generator from directory structure.
        
        Args:
            directory: Path to data directory
            class_mode: Type of label arrays
            shuffle: Whether to shuffle data
            
        Returns:
            Data generator
        """
        return self.datagen.flow_from_directory(
            directory,
            target_size=self.target_size,
            batch_size=self.batch_size,
            class_mode=class_mode,
            shuffle=shuffle
        )


def create_tf_dataset(image_paths: List[str], 
                     labels: List[int],
                     batch_size: int = 32,
                     shuffle: bool = True,
                     augment: bool = True) -> tf.data.Dataset:
    """
    Create TensorFlow dataset from image paths and labels.
    
    Args:
        image_paths: List of image file paths
        labels: List of corresponding labels
        batch_size: Batch size
        shuffle: Whether to shuffle data
        augment: Whether to apply augmentation
        
    Returns:
        TensorFlow dataset
    """
    def load_and_preprocess_image(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_image(image, channels=3)
        image = tf.image.resize(image, [224, 224])
        image = tf.cast(image, tf.float32) / 255.0
        return image, label
    
    # Create dataset
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(load_and_preprocess_image, 
                         num_parallel_calls=tf.data.AUTOTUNE)
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset
