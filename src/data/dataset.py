"""Dataset classes for food image classification and nutrition estimation."""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Union
import tensorflow as tf
from sklearn.model_selection import train_test_split
import logging

from .preprocessing import ImagePreprocessor, DataAugmentor
from .nutrition_db import NutritionDatabase


class FoodDataset:
    """Dataset class for food image classification."""
    
    def __init__(self, 
                 data_dir: str,
                 target_size: Tuple[int, int] = (224, 224),
                 validation_split: float = 0.2,
                 test_split: float = 0.1,
                 random_state: int = 42):
        """
        Initialize food dataset.
        
        Args:
            data_dir: Directory containing food images organized by class
            target_size: Target image size
            validation_split: Fraction of data for validation
            test_split: Fraction of data for testing
            random_state: Random seed for reproducibility
        """
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.validation_split = validation_split
        self.test_split = test_split
        self.random_state = random_state
        
        self.preprocessor = ImagePreprocessor(target_size)
        self.augmentor = DataAugmentor()
        self.logger = logging.getLogger(__name__)
        
        # Initialize dataset
        self.image_paths = []
        self.labels = []
        self.class_names = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        self._load_dataset()
    
    def _load_dataset(self) -> None:
        """Load dataset from directory structure."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory {self.data_dir} does not exist")
            return
        
        # Get class names from subdirectories
        self.class_names = sorted([d.name for d in self.data_dir.iterdir() 
                                 if d.is_dir()])
        
        if not self.class_names:
            self.logger.warning("No class directories found in data directory")
            return
        
        # Create class mappings
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        
        # Load image paths and labels
        for class_name in self.class_names:
            class_dir = self.data_dir / class_name
            class_idx = self.class_to_idx[class_name]
            
            # Get all image files in class directory
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in image_extensions:
                    self.image_paths.append(str(img_path))
                    self.labels.append(class_idx)
        
        self.logger.info(f"Loaded {len(self.image_paths)} images from {len(self.class_names)} classes")
    
    def split_dataset(self) -> Tuple[List[str], List[str], List[str], 
                                   List[int], List[int], List[int]]:
        """
        Split dataset into train, validation, and test sets.
        
        Returns:
            Tuple of (train_paths, val_paths, test_paths, train_labels, val_labels, test_labels)
        """
        if not self.image_paths:
            return [], [], [], [], [], []
        
        # First split: separate test set
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            self.image_paths, self.labels,
            test_size=self.test_split,
            random_state=self.random_state,
            stratify=self.labels
        )
        
        # Second split: separate train and validation
        val_size = self.validation_split / (1 - self.test_split)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels,
            test_size=val_size,
            random_state=self.random_state,
            stratify=train_val_labels
        )
        
        self.logger.info(f"Dataset split - Train: {len(train_paths)}, "
                        f"Val: {len(val_paths)}, Test: {len(test_paths)}")
        
        return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels
    
    def create_tf_dataset(self, 
                         image_paths: List[str],
                         labels: List[int],
                         batch_size: int = 32,
                         shuffle: bool = True,
                         augment: bool = False) -> tf.data.Dataset:
        """
        Create TensorFlow dataset.
        
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels
            batch_size: Batch size
            shuffle: Whether to shuffle data
            augment: Whether to apply data augmentation
            
        Returns:
            TensorFlow dataset
        """
        def load_and_preprocess_image(path, label):
            # Load image
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3)
            image = tf.image.resize(image, self.target_size)
            image = tf.cast(image, tf.float32) / 255.0
            
            # Apply augmentation if specified
            if augment:
                # Simple TensorFlow augmentations
                image = tf.image.random_flip_left_right(image)
                image = tf.image.random_brightness(image, 0.2)
                image = tf.image.random_contrast(image, 0.8, 1.2)
            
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
    
    def get_class_weights(self) -> Dict[int, float]:
        """Calculate class weights for imbalanced datasets."""
        if not self.labels:
            return {}
        
        from sklearn.utils.class_weight import compute_class_weight
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(self.labels),
            y=self.labels
        )
        
        return {i: weight for i, weight in enumerate(class_weights)}


class NutritionDataset:
    """Dataset class for nutrition estimation."""
    
    def __init__(self, 
                 nutrition_db: NutritionDatabase,
                 food_dataset: FoodDataset):
        """
        Initialize nutrition dataset.
        
        Args:
            nutrition_db: Nutrition database instance
            food_dataset: Food classification dataset
        """
        self.nutrition_db = nutrition_db
        self.food_dataset = food_dataset
        self.logger = logging.getLogger(__name__)
        
        # Nutrition targets
        self.nutrition_data = []
        self._load_nutrition_data()
    
    def _load_nutrition_data(self) -> None:
        """Load nutrition data for food classes."""
        for class_name in self.food_dataset.class_names:
            nutrition_info = self.nutrition_db.get_nutrition_info(class_name)
            
            if nutrition_info:
                self.nutrition_data.append([
                    nutrition_info['calories_per_100g'],
                    nutrition_info['protein_per_100g'],
                    nutrition_info['fat_per_100g'],
                    nutrition_info['carbs_per_100g']
                ])
            else:
                # Default values if nutrition info not found
                self.logger.warning(f"No nutrition info found for {class_name}, using defaults")
                self.nutrition_data.append([200.0, 10.0, 5.0, 30.0])  # Default values
        
        self.nutrition_data = np.array(self.nutrition_data)
        self.logger.info(f"Loaded nutrition data for {len(self.nutrition_data)} food classes")
    
    def get_nutrition_targets(self, labels: List[int]) -> np.ndarray:
        """
        Get nutrition targets for given labels.
        
        Args:
            labels: List of class labels
            
        Returns:
            Array of nutrition targets [calories, protein, fat, carbs]
        """
        return self.nutrition_data[labels]


class DataLoader:
    """Data loader for managing food datasets."""
    
    def __init__(self, config: Dict):
        """
        Initialize data loader.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.nutrition_db = NutritionDatabase(
            config.get('data', {}).get('nutrition_db_path', 'data/nutrition_db/nutrition.db')
        )
        
        self.food_dataset = None
        self.nutrition_dataset = None
    
    def load_food_dataset(self, data_dir: str) -> FoodDataset:
        """Load food classification dataset."""
        self.food_dataset = FoodDataset(
            data_dir=data_dir,
            target_size=tuple(self.config.get('data', {}).get('image_size', [224, 224])),
            validation_split=self.config.get('data', {}).get('validation_split', 0.2),
            test_split=self.config.get('data', {}).get('test_split', 0.1)
        )
        
        return self.food_dataset
    
    def load_nutrition_dataset(self) -> NutritionDataset:
        """Load nutrition estimation dataset."""
        if not self.food_dataset:
            raise ValueError("Food dataset must be loaded first")
        
        self.nutrition_dataset = NutritionDataset(
            nutrition_db=self.nutrition_db,
            food_dataset=self.food_dataset
        )
        
        return self.nutrition_dataset
    
    def prepare_datasets(self, data_dir: str, batch_size: int = 32) -> Dict[str, tf.data.Dataset]:
        """
        Prepare train, validation, and test datasets.
        
        Args:
            data_dir: Directory containing food images
            batch_size: Batch size for datasets
            
        Returns:
            Dictionary containing train, val, and test datasets
        """
        # Load datasets
        food_dataset = self.load_food_dataset(data_dir)
        nutrition_dataset = self.load_nutrition_dataset()
        
        # Split data
        train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = \
            food_dataset.split_dataset()
        
        # Create TensorFlow datasets
        datasets = {}
        
        if train_paths:
            datasets['train'] = food_dataset.create_tf_dataset(
                train_paths, train_labels, batch_size, shuffle=True, augment=True
            )
        
        if val_paths:
            datasets['val'] = food_dataset.create_tf_dataset(
                val_paths, val_labels, batch_size, shuffle=False, augment=False
            )
        
        if test_paths:
            datasets['test'] = food_dataset.create_tf_dataset(
                test_paths, test_labels, batch_size, shuffle=False, augment=False
            )
        
        return datasets


# Example usage
if __name__ == "__main__":
    # Test dataset loading
    config = {
        'data': {
            'image_size': [224, 224],
            'validation_split': 0.2,
            'test_split': 0.1,
            'nutrition_db_path': 'data/nutrition_db/nutrition.db'
        }
    }
    
    data_loader = DataLoader(config)
    
    # This would work if you have a data directory with food images
    # datasets = data_loader.prepare_datasets('data/raw/food_images')
    # print("Datasets prepared:", list(datasets.keys()))
