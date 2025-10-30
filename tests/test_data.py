"""Tests for data processing modules."""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path

from data.preprocessing import ImagePreprocessor, DataAugmentor
from data.nutrition_db import NutritionDatabase
from data.dataset import FoodDataset


class TestImagePreprocessor:
    """Test image preprocessing functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.preprocessor = ImagePreprocessor(target_size=(224, 224))
    
    def test_preprocess_image_shape(self):
        """Test image preprocessing output shape."""
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
        
        # Preprocess
        processed = self.preprocessor.preprocess_image(dummy_image)
        
        # Check shape
        assert processed.shape == (224, 224, 3)
        assert processed.dtype == np.float32
        assert 0 <= processed.min() <= processed.max() <= 1
    
    def test_preprocess_batch(self):
        """Test batch preprocessing."""
        # Create dummy images
        images = [
            np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8),
            np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
        ]
        
        # Preprocess batch
        processed_batch = self.preprocessor.preprocess_batch(images)
        
        # Check batch shape
        assert processed_batch.shape == (2, 224, 224, 3)
        assert processed_batch.dtype == np.float32
    
    def test_denormalize_image(self):
        """Test image denormalization."""
        # Create normalized image
        normalized = np.random.random((224, 224, 3)).astype(np.float32)
        
        # Denormalize
        denormalized = self.preprocessor.denormalize_image(normalized)
        
        # Check output
        assert denormalized.dtype == np.uint8
        assert 0 <= denormalized.min() <= denormalized.max() <= 255


class TestDataAugmentor:
    """Test data augmentation functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.augmentor = DataAugmentor()
    
    def test_augment_image_training(self):
        """Test training augmentation."""
        # Create dummy image
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Apply training augmentation
        augmented = self.augmentor.augment_image(image, training=True)
        
        # Check output (shape should be preserved)
        assert augmented.shape == image.shape
        assert isinstance(augmented, np.ndarray)
    
    def test_augment_image_validation(self):
        """Test validation preprocessing."""
        # Create dummy image
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Apply validation preprocessing
        processed = self.augmentor.augment_image(image, training=False)
        
        # Check output
        assert processed.shape == image.shape
        assert isinstance(processed, np.ndarray)


class TestNutritionDatabase:
    """Test nutrition database functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        # Create temporary database
        self.temp_db = tempfile.NamedTemporaryFile(suffix='.db', delete=False)
        self.temp_db.close()
        self.db = NutritionDatabase(self.temp_db.name)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        os.unlink(self.temp_db.name)
    
    def test_add_food_item(self):
        """Test adding food item to database."""
        success = self.db.add_food_item(
            name="test_apple",
            category="fruits",
            calories_per_100g=52,
            protein_per_100g=0.3,
            fat_per_100g=0.2,
            carbs_per_100g=14
        )
        
        assert success is True
    
    def test_get_nutrition_info(self):
        """Test retrieving nutrition information."""
        # Add test food
        self.db.add_food_item(
            name="test_banana",
            category="fruits",
            calories_per_100g=89,
            protein_per_100g=1.1,
            fat_per_100g=0.3,
            carbs_per_100g=23
        )
        
        # Retrieve nutrition info
        info = self.db.get_nutrition_info("test_banana")
        
        assert info is not None
        assert info['name'] == "test_banana"
        assert info['calories_per_100g'] == 89
        assert info['protein_per_100g'] == 1.1
    
    def test_search_foods(self):
        """Test food search functionality."""
        # Add test foods
        self.db.add_food_item("apple_red", "fruits", 52, 0.3, 0.2, 14)
        self.db.add_food_item("apple_green", "fruits", 50, 0.3, 0.2, 13)
        
        # Search for apples
        results = self.db.search_foods("apple")
        
        assert len(results) == 2
        assert all("apple" in result['name'] for result in results)
    
    def test_calculate_nutrition(self):
        """Test nutrition calculation for specific weight."""
        # Add test food
        self.db.add_food_item("test_food", "test", 100, 10, 5, 20)
        
        # Calculate nutrition for 150g
        nutrition = self.db.calculate_nutrition("test_food", 150)
        
        assert nutrition is not None
        assert nutrition['weight_grams'] == 150
        assert nutrition['calories'] == 150  # 100 * 1.5
        assert nutrition['protein'] == 15    # 10 * 1.5
    
    def test_nonexistent_food(self):
        """Test handling of nonexistent food."""
        info = self.db.get_nutrition_info("nonexistent_food")
        assert info is None
        
        nutrition = self.db.calculate_nutrition("nonexistent_food", 100)
        assert nutrition is None


class TestFoodDataset:
    """Test food dataset functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        # Create temporary directory structure
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir)
        
        # Create class directories
        (self.data_dir / "apple").mkdir()
        (self.data_dir / "banana").mkdir()
        
        # Create dummy image files
        for class_dir in ["apple", "banana"]:
            for i in range(5):
                (self.data_dir / class_dir / f"image_{i}.jpg").touch()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_dataset_loading(self):
        """Test dataset loading from directory."""
        dataset = FoodDataset(str(self.data_dir))
        
        assert len(dataset.class_names) == 2
        assert "apple" in dataset.class_names
        assert "banana" in dataset.class_names
        assert len(dataset.image_paths) == 10  # 5 images per class
        assert len(dataset.labels) == 10
    
    def test_class_mappings(self):
        """Test class name to index mappings."""
        dataset = FoodDataset(str(self.data_dir))
        
        assert len(dataset.class_to_idx) == 2
        assert len(dataset.idx_to_class) == 2
        
        # Check bidirectional mapping
        for class_name, idx in dataset.class_to_idx.items():
            assert dataset.idx_to_class[idx] == class_name
    
    def test_dataset_split(self):
        """Test dataset splitting."""
        dataset = FoodDataset(str(self.data_dir), validation_split=0.2, test_split=0.1)
        
        train_paths, val_paths, test_paths, train_labels, val_labels, test_labels = \
            dataset.split_dataset()
        
        total_images = len(train_paths) + len(val_paths) + len(test_paths)
        assert total_images == 10
        
        # Check that splits are reasonable
        assert len(train_paths) >= 6  # Should be majority
        assert len(val_paths) >= 1
        assert len(test_paths) >= 1
    
    def test_get_class_weights(self):
        """Test class weight calculation."""
        dataset = FoodDataset(str(self.data_dir))
        
        class_weights = dataset.get_class_weights()
        
        assert len(class_weights) == 2
        assert all(isinstance(weight, float) for weight in class_weights.values())
        assert all(weight > 0 for weight in class_weights.values())


if __name__ == "__main__":
    pytest.main([__file__])
