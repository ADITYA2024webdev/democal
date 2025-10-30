"""
Script to download and prepare food datasets for training.
This script helps users download popular food datasets like Food-101.
"""

import os
import sys
import requests
import tarfile
import zipfile
from pathlib import Path
from tqdm import tqdm
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.config import get_config


def download_file(url: str, destination: Path, chunk_size: int = 8192) -> bool:
    """
    Download a file with progress bar.
    
    Args:
        url: URL to download from
        destination: Local file path to save to
        chunk_size: Size of chunks to download
        
    Returns:
        True if successful, False otherwise
    """
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(destination, 'wb') as file, tqdm(
            desc=destination.name,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    file.write(chunk)
                    pbar.update(len(chunk))
        
        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False


def extract_archive(archive_path: Path, extract_to: Path) -> bool:
    """
    Extract archive file.
    
    Args:
        archive_path: Path to archive file
        extract_to: Directory to extract to
        
    Returns:
        True if successful, False otherwise
    """
    try:
        extract_to.mkdir(parents=True, exist_ok=True)
        
        if archive_path.suffix == '.zip':
            with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
            with tarfile.open(archive_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_to)
        else:
            print(f"Unsupported archive format: {archive_path.suffix}")
            return False
        
        return True
    except Exception as e:
        print(f"Error extracting {archive_path}: {e}")
        return False


def download_food101_dataset(data_dir: Path) -> bool:
    """
    Download Food-101 dataset.
    
    Args:
        data_dir: Directory to save dataset
        
    Returns:
        True if successful, False otherwise
    """
    print("Downloading Food-101 dataset...")
    
    # Food-101 dataset URL
    url = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
    archive_path = data_dir / "food-101.tar.gz"
    
    # Download dataset
    if not archive_path.exists():
        print(f"Downloading from {url}...")
        if not download_file(url, archive_path):
            return False
    else:
        print("Archive already exists, skipping download.")
    
    # Extract dataset
    extract_dir = data_dir / "food-101"
    if not extract_dir.exists():
        print("Extracting dataset...")
        if not extract_archive(archive_path, data_dir):
            return False
    else:
        print("Dataset already extracted.")
    
    print("Food-101 dataset ready!")
    return True


def download_sample_dataset(data_dir: Path) -> bool:
    """
    Create a small sample dataset for testing.
    
    Args:
        data_dir: Directory to save dataset
        
    Returns:
        True if successful, False otherwise
    """
    print("Creating sample dataset...")
    
    # Create sample directory structure
    sample_dir = data_dir / "sample_foods"
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Create some sample food categories
    categories = ["apple", "banana", "pizza", "burger", "salad"]
    
    for category in categories:
        category_dir = sample_dir / category
        category_dir.mkdir(exist_ok=True)
        
        # Create placeholder file
        placeholder_file = category_dir / "README.txt"
        with open(placeholder_file, 'w') as f:
            f.write(f"Place {category} images in this directory.\n")
            f.write("Supported formats: .jpg, .jpeg, .png, .bmp\n")
            f.write("Recommended: At least 100 images per category for good training results.\n")
    
    print(f"Sample dataset structure created at {sample_dir}")
    print("Add your own food images to the category folders to get started!")
    return True


def setup_nutrition_database():
    """Setup nutrition database with default data."""
    print("Setting up nutrition database...")
    
    try:
        from data.nutrition_db import NutritionDatabase
        
        # Initialize database (will create default data)
        db = NutritionDatabase()
        print("Nutrition database setup complete!")
        return True
    except Exception as e:
        print(f"Error setting up nutrition database: {e}")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Download and prepare food datasets")
    parser.add_argument(
        "--dataset",
        choices=["food101", "sample", "all"],
        default="sample",
        help="Dataset to download (default: sample)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory to save datasets (default: data/raw)"
    )
    
    args = parser.parse_args()
    
    # Get configuration
    config = get_config()
    
    # Setup data directory
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    success = True
    
    # Download requested dataset
    if args.dataset in ["food101", "all"]:
        success &= download_food101_dataset(data_dir)
    
    if args.dataset in ["sample", "all"]:
        success &= download_sample_dataset(data_dir)
    
    # Setup nutrition database
    success &= setup_nutrition_database()
    
    if success:
        print("\n✅ Data setup completed successfully!")
        print("\nNext steps:")
        print("1. Add food images to the appropriate category folders")
        print("2. Run training script: python scripts/train_model.py")
        print("3. Start the web app: streamlit run app.py")
    else:
        print("\n❌ Some errors occurred during data setup.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
