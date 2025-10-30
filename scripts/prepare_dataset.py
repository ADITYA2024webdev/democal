"""
Prepare food dataset for training.
This script organizes the dataset into proper structure for YOLO training.
"""

import os
import shutil
import json
import yaml
from pathlib import Path
from typing import Dict, List
import random
from PIL import Image
import numpy as np


class DatasetPreparator:
    """Prepare food dataset for YOLO training."""
    
    def __init__(self, source_dir: str, output_dir: str = "data/food_dataset"):
        """
        Initialize dataset preparator.
        
        Args:
            source_dir: Source directory containing raw dataset
            output_dir: Output directory for organized dataset
        """
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)
        self.train_split = 0.8
        self.val_split = 0.1
        self.test_split = 0.1
        
    def prepare_yolo_dataset(self):
        """Prepare dataset in YOLO format."""
        print("🚀 Starting dataset preparation for YOLO...")
        
        # Create directory structure
        self._create_directory_structure()
        
        # Scan and organize images
        food_classes = self._scan_dataset()
        
        # Create class mapping
        class_names = self._create_class_mapping(food_classes)
        
        # Split dataset
        self._split_dataset(food_classes)
        
        # Create YOLO config file
        self._create_yolo_config(class_names)
        
        print("✅ Dataset preparation complete!")
        print(f"📁 Dataset location: {self.output_dir}")
        print(f"📊 Total classes: {len(class_names)}")
        
        return class_names
    
    def _create_directory_structure(self):
        """Create YOLO dataset directory structure."""
        dirs = [
            self.output_dir / "images" / "train",
            self.output_dir / "images" / "val",
            self.output_dir / "images" / "test",
            self.output_dir / "labels" / "train",
            self.output_dir / "labels" / "val",
            self.output_dir / "labels" / "test",
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"✓ Created directory structure at {self.output_dir}")
    
    def _scan_dataset(self) -> Dict[str, List[Path]]:
        """
        Scan source directory for food images.
        Assumes structure: source_dir/class_name/image.jpg
        
        Returns:
            Dictionary mapping class names to image paths
        """
        food_classes = {}
        
        if not self.source_dir.exists():
            print(f"⚠️  Source directory not found: {self.source_dir}")
            print("Creating sample dataset structure...")
            return self._create_sample_dataset()
        
        # Scan for class directories
        for class_dir in self.source_dir.iterdir():
            if class_dir.is_dir():
                class_name = class_dir.name
                images = []
                
                # Find all images in class directory
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                    images.extend(list(class_dir.glob(ext)))
                
                if images:
                    food_classes[class_name] = images
                    print(f"  Found {len(images)} images for class '{class_name}'")
        
        print(f"✓ Scanned {len(food_classes)} food classes")
        return food_classes
    
    def _create_sample_dataset(self) -> Dict[str, List[Path]]:
        """Create a sample dataset structure for demonstration."""
        sample_classes = [
            "apple", "banana", "pizza", "burger", "sandwich",
            "biryani", "dosa", "idli", "samosa", "dal_tadka"
        ]
        
        print("Creating sample dataset structure...")
        food_classes = {}
        
        for class_name in sample_classes:
            class_dir = self.source_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            food_classes[class_name] = []
        
        print(f"✓ Created sample structure for {len(sample_classes)} classes")
        print(f"📝 Please add images to: {self.source_dir}")
        
        return food_classes
    
    def _create_class_mapping(self, food_classes: Dict[str, List[Path]]) -> List[str]:
        """Create class name mapping."""
        class_names = sorted(food_classes.keys())
        
        # Save class names to JSON
        class_names_file = self.output_dir / "class_names.json"
        with open(class_names_file, 'w') as f:
            json.dump(class_names, f, indent=2)
        
        print(f"✓ Saved class names to {class_names_file}")
        return class_names
    
    def _split_dataset(self, food_classes: Dict[str, List[Path]]):
        """Split dataset into train/val/test sets."""
        class_to_id = {name: idx for idx, name in enumerate(sorted(food_classes.keys()))}
        
        for class_name, image_paths in food_classes.items():
            if not image_paths:
                continue
            
            # Shuffle images
            random.shuffle(image_paths)
            
            # Calculate split indices
            n_images = len(image_paths)
            n_train = int(n_images * self.train_split)
            n_val = int(n_images * self.val_split)
            
            # Split images
            train_images = image_paths[:n_train]
            val_images = image_paths[n_train:n_train + n_val]
            test_images = image_paths[n_train + n_val:]
            
            # Copy images and create labels
            class_id = class_to_id[class_name]
            
            self._copy_images_and_labels(train_images, "train", class_id, class_name)
            self._copy_images_and_labels(val_images, "val", class_id, class_name)
            self._copy_images_and_labels(test_images, "test", class_id, class_name)
        
        print("✓ Dataset split complete")
    
    def _copy_images_and_labels(self, image_paths: List[Path], split: str, 
                                class_id: int, class_name: str):
        """Copy images and create YOLO format labels."""
        for img_path in image_paths:
            # Copy image
            dest_img = self.output_dir / "images" / split / f"{class_name}_{img_path.name}"
            
            try:
                # Verify image can be opened
                img = Image.open(img_path)
                img_width, img_height = img.size
                img.close()
                
                shutil.copy2(img_path, dest_img)
                
                # Create YOLO label (assuming full image is the object)
                # Format: class_id center_x center_y width height (normalized)
                label_content = f"{class_id} 0.5 0.5 0.9 0.9\n"
                
                label_file = self.output_dir / "labels" / split / f"{class_name}_{img_path.stem}.txt"
                with open(label_file, 'w') as f:
                    f.write(label_content)
                    
            except Exception as e:
                print(f"  ⚠️  Error processing {img_path}: {e}")
    
    def _create_yolo_config(self, class_names: List[str]):
        """Create YOLO dataset configuration file."""
        config = {
            'path': str(self.output_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(class_names),
            'names': class_names
        }
        
        config_file = self.output_dir / "dataset.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"✓ Created YOLO config: {config_file}")
        
        return config_file


def main():
    """Main function to prepare dataset."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare food dataset for YOLO training")
    parser.add_argument("--source", type=str, default="data/raw_food_images",
                       help="Source directory containing food images")
    parser.add_argument("--output", type=str, default="data/food_dataset",
                       help="Output directory for organized dataset")
    parser.add_argument("--train-split", type=float, default=0.8,
                       help="Training set split ratio")
    parser.add_argument("--val-split", type=float, default=0.1,
                       help="Validation set split ratio")
    
    args = parser.parse_args()
    
    # Create preparator
    preparator = DatasetPreparator(args.source, args.output)
    preparator.train_split = args.train_split
    preparator.val_split = args.val_split
    preparator.test_split = 1.0 - args.train_split - args.val_split
    
    # Prepare dataset
    class_names = preparator.prepare_yolo_dataset()
    
    print("\n" + "="*60)
    print("📊 Dataset Summary:")
    print("="*60)
    print(f"Classes: {', '.join(class_names[:10])}" + ("..." if len(class_names) > 10 else ""))
    print(f"Total classes: {len(class_names)}")
    print(f"Dataset location: {preparator.output_dir}")
    print("\n✅ Ready for training!")
    print(f"Run: python scripts/train_yolo.py --data {preparator.output_dir}/dataset.yaml")


if __name__ == "__main__":
    main()

