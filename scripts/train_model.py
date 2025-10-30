"""
Training script for DemoCal food classification and nutrition estimation models.
"""

import sys
import argparse
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from utils.config import get_config, setup_directories
from training.trainer import ModelTrainer
from training.utils import setup_training


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train DemoCal models")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing food images organized by class"
    )
    parser.add_argument(
        "--model-type",
        choices=["classification", "nutrition", "both"],
        default="both",
        help="Type of model to train (default: both)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of training epochs (overrides config)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--gpu-memory-growth",
        action="store_true",
        default=True,
        help="Enable GPU memory growth"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="models",
        help="Directory to save trained models"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = get_config()
    
    # Override config with command line arguments
    if args.epochs:
        config.set('training.epochs', args.epochs)
    if args.batch_size:
        config.set('data.batch_size', args.batch_size)
    if args.learning_rate:
        config.set('training.learning_rate', args.learning_rate)
    
    # Setup training environment
    setup_training(config._config, args.gpu_memory_growth)
    setup_directories(config)
    
    # Validate data directory
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"❌ Error: Data directory {data_dir} does not exist")
        print("Please run: python scripts/download_data.py --dataset sample")
        return 1
    
    # Check if data directory has subdirectories (classes)
    class_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    if not class_dirs:
        print(f"❌ Error: No class directories found in {data_dir}")
        print("Expected structure: data_dir/class_name/images.jpg")
        return 1
    
    print(f"📁 Found {len(class_dirs)} food classes in {data_dir}")
    print(f"Classes: {[d.name for d in class_dirs[:5]]}{'...' if len(class_dirs) > 5 else ''}")
    
    # Create trainer
    trainer = ModelTrainer(config)
    
    try:
        if args.model_type == "classification":
            print("🚀 Starting classification model training...")
            datasets = trainer.prepare_data(str(data_dir))
            results = trainer.train_classification_model(datasets)
            print("✅ Classification model training completed!")
            print(f"Best validation accuracy: {results['best_val_accuracy']:.4f}")
            
        elif args.model_type == "nutrition":
            print("🚀 Starting nutrition model training...")
            # Need to load pre-trained classification model
            classification_model_path = Path(args.save_dir) / "classification" / "food_classifier.h5"
            if not classification_model_path.exists():
                print("❌ Error: Classification model not found. Train classification model first.")
                return 1
            
            trainer.classification_model = trainer.FoodClassifier(num_classes=len(class_dirs))
            trainer.classification_model.load_model(str(classification_model_path))
            
            datasets = trainer.prepare_data(str(data_dir))
            results = trainer.train_nutrition_model(datasets)
            print("✅ Nutrition model training completed!")
            print(f"Best validation loss: {results['best_val_loss']:.4f}")
            
        else:  # both
            print("🚀 Starting complete pipeline training...")
            results = trainer.train_complete_pipeline(str(data_dir))
            print("✅ Complete pipeline training completed!")
            print(f"Classification accuracy: {results['classification']['best_val_accuracy']:.4f}")
            print(f"Nutrition loss: {results['nutrition']['best_val_loss']:.4f}")
        
        print(f"\n📊 Training results saved to: logs/")
        print(f"🎯 Models saved to: {args.save_dir}/")
        print("\nNext steps:")
        print("1. Test the models: python scripts/test_model.py")
        print("2. Start the web app: streamlit run app.py")
        
        return 0
        
    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
