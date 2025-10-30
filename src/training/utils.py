"""Training utilities and helper functions."""

import os
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging
import matplotlib.pyplot as plt
import seaborn as sns


def setup_training(config: Dict, gpu_memory_growth: bool = True) -> None:
    """
    Setup training environment.
    
    Args:
        config: Configuration dictionary
        gpu_memory_growth: Whether to enable GPU memory growth
    """
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.get('logging', {}).get('level', 'INFO')),
        format=config.get('logging', {}).get('format', 
                                           '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    )
    
    # Setup GPU
    if gpu_memory_growth:
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logging.info(f"Enabled memory growth for {len(gpus)} GPU(s)")
            except RuntimeError as e:
                logging.warning(f"GPU setup error: {e}")
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Create necessary directories
    directories = [
        config.get('paths', {}).get('models_dir', 'models'),
        config.get('paths', {}).get('logs_dir', 'logs'),
        config.get('paths', {}).get('temp_dir', 'temp'),
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logging.info("Training environment setup complete")


def save_training_history(history: tf.keras.callbacks.History, 
                         filepath: str) -> None:
    """
    Save training history to JSON file.
    
    Args:
        history: Keras training history
        filepath: Path to save file
    """
    history_dict = {}
    for key, values in history.history.items():
        history_dict[key] = [float(val) for val in values]
    
    with open(filepath, 'w') as f:
        json.dump(history_dict, f, indent=2)
    
    logging.info(f"Training history saved to {filepath}")


def plot_training_history(history: tf.keras.callbacks.History,
                         save_path: Optional[str] = None,
                         show_plot: bool = False) -> None:
    """
    Plot training history.
    
    Args:
        history: Keras training history
        save_path: Path to save plot
        show_plot: Whether to display plot
    """
    plt.style.use('seaborn-v0_8')
    
    metrics = list(history.history.keys())
    train_metrics = [m for m in metrics if not m.startswith('val_')]
    
    n_metrics = len(train_metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 4))
    
    if n_metrics == 1:
        axes = [axes]
    
    for i, metric in enumerate(train_metrics):
        ax = axes[i]
        
        # Plot training metric
        ax.plot(history.history[metric], label=f'Training {metric}', linewidth=2)
        
        # Plot validation metric if available
        val_metric = f'val_{metric}'
        if val_metric in history.history:
            ax.plot(history.history[val_metric], label=f'Validation {metric}', linewidth=2)
        
        ax.set_title(f'{metric.capitalize()} Over Time')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logging.info(f"Training plot saved to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def create_callbacks(config: Dict, 
                    model_name: str = "model") -> List[tf.keras.callbacks.Callback]:
    """
    Create training callbacks.
    
    Args:
        config: Configuration dictionary
        model_name: Name for model checkpoints
        
    Returns:
        List of callbacks
    """
    callbacks = []
    
    training_config = config.get('training', {})
    
    # Early stopping
    if training_config.get('early_stopping_patience', 0) > 0:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=training_config.get('early_stopping_patience', 10),
                restore_best_weights=True,
                verbose=1
            )
        )
    
    # Reduce learning rate on plateau
    if training_config.get('reduce_lr_patience', 0) > 0:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=training_config.get('reduce_lr_factor', 0.5),
                patience=training_config.get('reduce_lr_patience', 5),
                min_lr=1e-7,
                verbose=1
            )
        )
    
    # Model checkpoint
    models_dir = config.get('paths', {}).get('models_dir', 'models')
    checkpoint_path = f"{models_dir}/weights/best_{model_name}.h5"
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        )
    )
    
    # Learning rate scheduler (optional)
    if training_config.get('lr_schedule', False):
        def lr_schedule(epoch, lr):
            if epoch < 10:
                return lr
            else:
                return lr * tf.math.exp(-0.1)
        
        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(lr_schedule, verbose=1)
        )
    
    return callbacks


def calculate_class_weights(labels: np.ndarray) -> Dict[int, float]:
    """
    Calculate class weights for imbalanced datasets.
    
    Args:
        labels: Array of class labels
        
    Returns:
        Dictionary mapping class indices to weights
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    unique_classes = np.unique(labels)
    class_weights = compute_class_weight(
        'balanced',
        classes=unique_classes,
        y=labels
    )
    
    return {int(cls): float(weight) for cls, weight in zip(unique_classes, class_weights)}


def evaluate_model_performance(model: tf.keras.Model,
                             test_dataset: tf.data.Dataset,
                             class_names: List[str] = None) -> Dict[str, Any]:
    """
    Evaluate model performance and generate detailed metrics.
    
    Args:
        model: Trained Keras model
        test_dataset: Test dataset
        class_names: List of class names
        
    Returns:
        Dictionary containing evaluation metrics
    """
    # Get predictions
    y_true = []
    y_pred = []
    
    for batch_x, batch_y in test_dataset:
        predictions = model.predict(batch_x, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(np.argmax(batch_y, axis=1) if len(batch_y.shape) > 1 else batch_y)
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
    
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y_true, y_pred, average=None)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    results = {
        'overall_metrics': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        },
        'per_class_metrics': {},
        'confusion_matrix': cm.tolist()
    }
    
    # Add per-class metrics
    for i, (p, r, f, s) in enumerate(zip(precision_per_class, recall_per_class, 
                                        f1_per_class, support_per_class)):
        class_name = class_names[i] if class_names and i < len(class_names) else f"class_{i}"
        results['per_class_metrics'][class_name] = {
            'precision': float(p),
            'recall': float(r),
            'f1_score': float(f),
            'support': int(s)
        }
    
    return results


def plot_confusion_matrix(confusion_matrix: np.ndarray,
                         class_names: List[str] = None,
                         save_path: Optional[str] = None,
                         normalize: bool = True) -> None:
    """
    Plot confusion matrix.
    
    Args:
        confusion_matrix: Confusion matrix array
        class_names: List of class names
        save_path: Path to save plot
        normalize: Whether to normalize the matrix
    """
    if normalize:
        cm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
        title = 'Normalized Confusion Matrix'
        fmt = '.2f'
    else:
        cm = confusion_matrix
        title = 'Confusion Matrix'
        fmt = 'd'
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logging.info(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def save_model_info(model: tf.keras.Model,
                   config: Dict,
                   training_results: Dict,
                   save_path: str) -> None:
    """
    Save comprehensive model information.
    
    Args:
        model: Trained model
        config: Configuration used for training
        training_results: Training results
        save_path: Path to save model info
    """
    model_info = {
        'model_architecture': {
            'total_params': model.count_params(),
            'trainable_params': sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]),
            'non_trainable_params': sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights]),
            'layers': len(model.layers)
        },
        'training_config': config,
        'training_results': training_results,
        'model_summary': []
    }
    
    # Capture model summary
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    model_info['model_summary'] = summary_lines
    
    with open(save_path, 'w') as f:
        json.dump(model_info, f, indent=2, default=str)
    
    logging.info(f"Model info saved to {save_path}")


# Example usage
if __name__ == "__main__":
    # Test utilities
    print("Training utilities loaded successfully!")
    
    # Test callback creation
    config = {
        'training': {
            'early_stopping_patience': 10,
            'reduce_lr_patience': 5,
            'reduce_lr_factor': 0.5
        },
        'paths': {
            'models_dir': 'models'
        }
    }
    
    callbacks = create_callbacks(config, "test_model")
    print(f"Created {len(callbacks)} callbacks")
