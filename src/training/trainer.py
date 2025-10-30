"""Model training utilities and trainer class."""

import os
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import matplotlib.pyplot as plt

from ..models.classification import FoodClassifier
from ..models.regression import NutritionRegressor
from ..data.dataset import DataLoader
from ..utils.config import Config


class ModelTrainer:
    """Unified trainer for food classification and nutrition models."""
    
    def __init__(self, config: Config):
        """
        Initialize model trainer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Setup directories
        self.models_dir = Path(config.get('paths.models_dir', 'models'))
        self.logs_dir = Path(config.get('paths.logs_dir', 'logs'))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize data loader
        self.data_loader = DataLoader(config.get_dict())
        
        # Models
        self.classification_model = None
        self.nutrition_model = None
        
        # Training history
        self.classification_history = None
        self.nutrition_history = None
    
    def prepare_data(self, data_dir: str) -> Dict[str, tf.data.Dataset]:
        """
        Prepare training datasets.
        
        Args:
            data_dir: Directory containing food images
            
        Returns:
            Dictionary of datasets
        """
        self.logger.info(f"Preparing data from {data_dir}")
        
        batch_size = self.config.get('data.batch_size', 32)
        datasets = self.data_loader.prepare_datasets(data_dir, batch_size)
        
        self.logger.info(f"Prepared {len(datasets)} datasets")
        return datasets
    
    def train_classification_model(self, 
                                 datasets: Dict[str, tf.data.Dataset],
                                 save_path: Optional[str] = None) -> Dict:
        """
        Train food classification model.
        
        Args:
            datasets: Training datasets
            save_path: Path to save trained model
            
        Returns:
            Training metrics
        """
        self.logger.info("Starting classification model training")
        
        # Get configuration
        model_config = self.config.get('model.classification', {})
        training_config = self.config.get('training', {})
        
        # Create model
        num_classes = len(self.data_loader.food_dataset.class_names)
        self.classification_model = FoodClassifier(
            num_classes=num_classes,
            architecture=model_config.get('architecture', 'efficientnet_b0'),
            pretrained=model_config.get('pretrained', True),
            fine_tune_layers=model_config.get('fine_tune_layers', 50),
            dropout_rate=model_config.get('dropout_rate', 0.3)
        )
        
        # Compile model
        self.classification_model.compile_model(
            optimizer=training_config.get('optimizer', 'adam'),
            learning_rate=training_config.get('learning_rate', 0.001)
        )
        
        # Get class weights if enabled
        class_weights = None
        if training_config.get('class_weights', True):
            class_weights = self.data_loader.food_dataset.get_class_weights()
            self.logger.info("Using class weights for imbalanced data")
        
        # Train model
        self.classification_history = self.classification_model.train(
            train_dataset=datasets['train'],
            validation_dataset=datasets['val'],
            epochs=training_config.get('epochs', 100),
            class_weights=class_weights
        )
        
        # Save model
        if save_path is None:
            save_path = self.models_dir / 'classification' / 'food_classifier.h5'
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.classification_model.save_model(str(save_path))
        
        # Evaluate on test set if available
        test_metrics = {}
        if 'test' in datasets:
            test_metrics = self.classification_model.evaluate(datasets['test'])
            self.logger.info(f"Test metrics: {test_metrics}")
        
        # Save training history
        self._save_training_history(
            self.classification_history,
            self.logs_dir / 'classification_history.json'
        )
        
        # Plot training curves
        self._plot_training_curves(
            self.classification_history,
            self.logs_dir / 'classification_training_curves.png'
        )
        
        return {
            'final_metrics': test_metrics,
            'best_val_accuracy': max(self.classification_history.history.get('val_accuracy', [0])),
            'total_epochs': len(self.classification_history.history['loss'])
        }
    
    def train_nutrition_model(self,
                            datasets: Dict[str, tf.data.Dataset],
                            save_path: Optional[str] = None) -> Dict:
        """
        Train nutrition estimation model.
        
        Args:
            datasets: Training datasets
            save_path: Path to save trained model
            
        Returns:
            Training metrics
        """
        self.logger.info("Starting nutrition model training")
        
        # Extract features using classification model
        if self.classification_model is None:
            raise ValueError("Classification model must be trained first")
        
        # Get configuration
        model_config = self.config.get('model.regression', {})
        training_config = self.config.get('training', {})
        
        # Extract features and nutrition targets
        train_features, train_nutrition = self._extract_features_and_nutrition(datasets['train'])
        val_features, val_nutrition = self._extract_features_and_nutrition(datasets['val'])
        
        # Create nutrition model
        feature_dim = train_features.shape[1]
        self.nutrition_model = NutritionRegressor(
            input_features=feature_dim,
            hidden_units=model_config.get('hidden_units', [512, 256, 128]),
            dropout_rate=model_config.get('dropout_rate', 0.3),
            activation=model_config.get('activation', 'relu')
        )
        
        # Compile model
        self.nutrition_model.compile_model(
            optimizer=training_config.get('optimizer', 'adam'),
            learning_rate=training_config.get('learning_rate', 0.001)
        )
        
        # Train model
        self.nutrition_history = self.nutrition_model.train(
            train_features=train_features,
            train_targets=train_nutrition,
            validation_features=val_features,
            validation_targets=val_nutrition,
            epochs=training_config.get('epochs', 100),
            batch_size=self.config.get('data.batch_size', 32)
        )
        
        # Save model
        if save_path is None:
            save_path = self.models_dir / 'regression' / 'nutrition_regressor.h5'
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.nutrition_model.save_model(str(save_path))
        
        # Evaluate on test set if available
        test_metrics = {}
        if 'test' in datasets:
            test_features, test_nutrition = self._extract_features_and_nutrition(datasets['test'])
            test_metrics = self.nutrition_model.evaluate(test_features, test_nutrition)
            self.logger.info(f"Test metrics: {test_metrics}")
        
        # Save training history
        self._save_training_history(
            self.nutrition_history,
            self.logs_dir / 'nutrition_history.json'
        )
        
        # Plot training curves
        self._plot_training_curves(
            self.nutrition_history,
            self.logs_dir / 'nutrition_training_curves.png'
        )
        
        return {
            'final_metrics': test_metrics,
            'best_val_loss': min(self.nutrition_history.history.get('val_loss', [float('inf')])),
            'total_epochs': len(self.nutrition_history.history['loss'])
        }
    
    def _extract_features_and_nutrition(self, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features and nutrition targets from dataset."""
        # Create feature extractor from classification model
        feature_extractor = tf.keras.Model(
            inputs=self.classification_model.model.input,
            outputs=self.classification_model.model.get_layer('global_average_pooling2d').output
        )
        
        features_list = []
        nutrition_list = []
        
        for batch_images, batch_labels in dataset:
            # Extract features
            batch_features = feature_extractor.predict(batch_images, verbose=0)
            features_list.append(batch_features)
            
            # Get nutrition targets
            batch_nutrition = self.data_loader.nutrition_dataset.get_nutrition_targets(
                batch_labels.numpy()
            )
            nutrition_list.append(batch_nutrition)
        
        features = np.vstack(features_list)
        nutrition = np.vstack(nutrition_list)
        
        return features, nutrition
    
    def _save_training_history(self, history, filepath: Path) -> None:
        """Save training history to JSON file."""
        history_dict = {key: [float(val) for val in values] 
                       for key, values in history.history.items()}
        
        with open(filepath, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        self.logger.info(f"Training history saved to {filepath}")
    
    def _plot_training_curves(self, history, filepath: Path) -> None:
        """Plot and save training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Loss
        axes[0, 0].plot(history.history['loss'], label='Training Loss')
        if 'val_loss' in history.history:
            axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        
        # Accuracy (if available)
        if 'accuracy' in history.history:
            axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
            if 'val_accuracy' in history.history:
                axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
            axes[0, 1].set_title('Model Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
        
        # MAE (if available)
        if 'mae' in history.history:
            axes[1, 0].plot(history.history['mae'], label='Training MAE')
            if 'val_mae' in history.history:
                axes[1, 0].plot(history.history['val_mae'], label='Validation MAE')
            axes[1, 0].set_title('Mean Absolute Error')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('MAE')
            axes[1, 0].legend()
        
        # Learning rate (if available)
        if 'lr' in history.history:
            axes[1, 1].plot(history.history['lr'], label='Learning Rate')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Training curves saved to {filepath}")
    
    def train_complete_pipeline(self, data_dir: str) -> Dict:
        """
        Train complete pipeline (classification + nutrition).
        
        Args:
            data_dir: Directory containing food images
            
        Returns:
            Combined training results
        """
        self.logger.info("Starting complete pipeline training")
        
        # Prepare data
        datasets = self.prepare_data(data_dir)
        
        # Train classification model
        classification_results = self.train_classification_model(datasets)
        
        # Train nutrition model
        nutrition_results = self.train_nutrition_model(datasets)
        
        # Combined results
        results = {
            'classification': classification_results,
            'nutrition': nutrition_results,
            'data_info': {
                'num_classes': len(self.data_loader.food_dataset.class_names),
                'class_names': self.data_loader.food_dataset.class_names,
                'total_images': len(self.data_loader.food_dataset.image_paths)
            }
        }
        
        # Save combined results
        results_path = self.logs_dir / 'training_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info("Complete pipeline training finished")
        return results


# Example usage
if __name__ == "__main__":
    from ..utils.config import get_config
    
    # Get configuration
    config = get_config()
    
    # Create trainer
    trainer = ModelTrainer(config)
    
    # Train complete pipeline (would need actual data)
    # results = trainer.train_complete_pipeline('data/raw/sample_foods')
    # print("Training completed:", results)
