"""
Train YOLO model on food dataset.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import yaml
import torch
import os


class YOLOTrainer:
    """Train YOLO model for food detection."""
    
    def __init__(self, 
                 data_config: str,
                 model_size: str = 'n',
                 epochs: int = 100,
                 batch_size: int = 16,
                 img_size: int = 640,
                 device: str = None):
        """
        Initialize YOLO trainer.
        
        Args:
            data_config: Path to dataset YAML config
            model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
            epochs: Number of training epochs
            batch_size: Batch size for training
            img_size: Input image size
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        self.data_config = Path(data_config)
        self.model_size = model_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.img_size = img_size
        
        # Auto-detect device if not specified
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Load dataset config
        with open(self.data_config, 'r') as f:
            self.dataset_config = yaml.safe_load(f)
        
        self.num_classes = self.dataset_config['nc']
        self.class_names = self.dataset_config['names']
        
        print(f"🚀 YOLO Trainer Initialized")
        print(f"   Model: YOLOv8{model_size}")
        print(f"   Classes: {self.num_classes}")
        print(f"   Device: {self.device}")
        print(f"   Epochs: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Image size: {img_size}")
    
    def train(self, pretrained: bool = True, resume: bool = False):
        """
        Train the YOLO model.
        
        Args:
            pretrained: Whether to use pretrained weights
            resume: Whether to resume from last checkpoint
        """
        print("\n" + "="*60)
        print("🏋️  Starting Training")
        print("="*60 + "\n")
        
        # Initialize model
        if resume:
            # Resume from last checkpoint
            model_path = 'runs/detect/train/weights/last.pt'
            if Path(model_path).exists():
                print(f"📂 Resuming from checkpoint: {model_path}")
                model = YOLO(model_path)
            else:
                print("⚠️  No checkpoint found, starting fresh")
                model = YOLO(f'yolov8{self.model_size}.pt' if pretrained else f'yolov8{self.model_size}.yaml')
        else:
            # Start fresh
            if pretrained:
                print(f"📥 Loading pretrained YOLOv8{self.model_size} weights")
                model = YOLO(f'yolov8{self.model_size}.pt')
            else:
                print(f"🆕 Training from scratch with YOLOv8{self.model_size}")
                model = YOLO(f'yolov8{self.model_size}.yaml')
        
        # Train the model
        results = model.train(
            data=str(self.data_config),
            epochs=self.epochs,
            batch=self.batch_size,
            imgsz=self.img_size,
            device=self.device,
            project='runs/detect',
            name='food_detection',
            exist_ok=True,
            pretrained=pretrained,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            pose=12.0,
            kobj=1.0,
            label_smoothing=0.0,
            nbs=64,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.0,
            copy_paste=0.0,
            verbose=True,
            save=True,
            save_period=-1,
            cache=False,
            plots=True,
            overlap_mask=True,
            mask_ratio=4,
            dropout=0.0,
            val=True,
            split='val',
            save_json=False,
            save_hybrid=False,
            conf=None,
            iou=0.7,
            max_det=300,
            half=False,
            dnn=False,
            amp=True,
            fraction=1.0,
            profile=False,
            freeze=None,
            multi_scale=False,
            single_cls=False,
            rect=False,
            cos_lr=False,
            close_mosaic=10,
            resume=resume,
            amp_scale_factor=1.0,
            patience=50,
            workers=8,
            seed=0,
        )
        
        print("\n" + "="*60)
        print("✅ Training Complete!")
        print("="*60)
        
        return results
    
    def validate(self, weights_path: str = None):
        """
        Validate the trained model.
        
        Args:
            weights_path: Path to model weights (uses best.pt if None)
        """
        if weights_path is None:
            weights_path = 'runs/detect/food_detection/weights/best.pt'
        
        if not Path(weights_path).exists():
            print(f"❌ Weights not found: {weights_path}")
            return None
        
        print(f"\n📊 Validating model: {weights_path}")
        
        model = YOLO(weights_path)
        results = model.val(
            data=str(self.data_config),
            batch=self.batch_size,
            imgsz=self.img_size,
            device=self.device,
            plots=True,
            save_json=True,
            save_hybrid=False,
            conf=0.001,
            iou=0.6,
            max_det=300,
            half=False,
            dnn=False,
            split='val',
            verbose=True
        )
        
        print("\n✅ Validation complete!")
        return results
    
    def export_model(self, weights_path: str = None, format: str = 'onnx'):
        """
        Export trained model to different formats.
        
        Args:
            weights_path: Path to model weights
            format: Export format ('onnx', 'torchscript', 'coreml', etc.)
        """
        if weights_path is None:
            weights_path = 'runs/detect/food_detection/weights/best.pt'
        
        if not Path(weights_path).exists():
            print(f"❌ Weights not found: {weights_path}")
            return None
        
        print(f"\n📦 Exporting model to {format} format...")
        
        model = YOLO(weights_path)
        export_path = model.export(format=format)
        
        print(f"✅ Model exported to: {export_path}")
        return export_path
    
    def save_for_deployment(self, weights_path: str = None):
        """
        Save model for deployment in the app.
        
        Args:
            weights_path: Path to model weights
        """
        if weights_path is None:
            weights_path = 'runs/detect/food_detection/weights/best.pt'
        
        if not Path(weights_path).exists():
            print(f"❌ Weights not found: {weights_path}")
            return False
        
        # Create models directory
        models_dir = Path('models/yolo')
        models_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy best weights
        import shutil
        dest_path = models_dir / 'food_yolo.pt'
        shutil.copy2(weights_path, dest_path)
        
        # Save class names
        import json
        class_names_path = Path('models/class_names.json')
        with open(class_names_path, 'w') as f:
            json.dump(self.class_names, f, indent=2)
        
        print(f"\n✅ Model saved for deployment:")
        print(f"   Weights: {dest_path}")
        print(f"   Classes: {class_names_path}")
        
        return True


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train YOLO model on food dataset")
    parser.add_argument("--data", type=str, required=True,
                       help="Path to dataset YAML config")
    parser.add_argument("--model", type=str, default='n',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help="YOLO model size (n=nano, s=small, m=medium, l=large, x=xlarge)")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--img-size", type=int, default=640,
                       help="Input image size")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cuda/cpu)")
    parser.add_argument("--pretrained", action="store_true", default=True,
                       help="Use pretrained weights")
    parser.add_argument("--resume", action="store_true",
                       help="Resume from last checkpoint")
    parser.add_argument("--validate", action="store_true",
                       help="Run validation after training")
    parser.add_argument("--export", type=str, default=None,
                       help="Export format (onnx, torchscript, etc.)")
    parser.add_argument("--deploy", action="store_true",
                       help="Save model for deployment")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = YOLOTrainer(
        data_config=args.data,
        model_size=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.img_size,
        device=args.device
    )
    
    # Train model
    results = trainer.train(pretrained=args.pretrained, resume=args.resume)
    
    # Validate if requested
    if args.validate:
        trainer.validate()
    
    # Export if requested
    if args.export:
        trainer.export_model(format=args.export)
    
    # Save for deployment if requested
    if args.deploy:
        trainer.save_for_deployment()
    
    print("\n🎉 All done!")


if __name__ == "__main__":
    main()

