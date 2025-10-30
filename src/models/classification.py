"""Food classification model using CNN architectures."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, applications
import numpy as np
from typing import Tuple, List, Dict, Optional
import logging


class FoodClassifier:
    """Food classification model wrapper."""
    
    def __init__(self, 
                 num_classes: int,
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 architecture: str = "efficientnet_b0",
                 pretrained: bool = True,
                 fine_tune_layers: int = 50,
                 dropout_rate: float = 0.3):
        """
        Initialize food classifier.
        
        Args:
            num_classes: Number of food classes
            input_shape: Input image shape
            architecture: Base architecture to use
            pretrained: Whether to use pretrained weights
            fine_tune_layers: Number of layers to fine-tune
            dropout_rate: Dropout rate for regularization
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.architecture = architecture
        self.pretrained = pretrained
        self.fine_tune_layers = fine_tune_layers
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        # Build model
        self._build_model()
    
    def _build_model(self) -> None:
        """Build the classification model."""
        self.model = create_classification_model(
            num_classes=self.num_classes,
            input_shape=self.input_shape,
            architecture=self.architecture,
            pretrained=self.pretrained,
            fine_tune_layers=self.fine_tune_layers,
            dropout_rate=self.dropout_rate
        )
        
        self.logger.info(f"Built {self.architecture} model with {self.num_classes} classes")
    
    def compile_model(self, 
                     optimizer: str = "adam",
                     learning_rate: float = 0.001,
                     loss: str = "categorical_crossentropy",
                     metrics: List[str] = None) -> None:
        """
        Compile the model.
        
        Args:
            optimizer: Optimizer to use
            learning_rate: Learning rate
            loss: Loss function
            metrics: List of metrics to track
        """
        if metrics is None:
            metrics = ["accuracy", "top_5_accuracy"]
        
        # Create optimizer
        if optimizer.lower() == "adam":
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer.lower() == "sgd":
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        else:
            opt = optimizer
        
        self.model.compile(
            optimizer=opt,
            loss=loss,
            metrics=metrics
        )
        
        self.logger.info(f"Model compiled with {optimizer} optimizer")
    
    def train(self, 
              train_dataset: tf.data.Dataset,
              validation_dataset: tf.data.Dataset,
              epochs: int = 100,
              callbacks: List = None,
              class_weights: Dict = None) -> keras.callbacks.History:
        """
        Train the model.
        
        Args:
            train_dataset: Training dataset
            validation_dataset: Validation dataset
            epochs: Number of epochs
            callbacks: List of callbacks
            class_weights: Class weights for imbalanced data
            
        Returns:
            Training history
        """
        if callbacks is None:
            callbacks = self._get_default_callbacks()
        
        history = self.model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        return history
    
    def _get_default_callbacks(self) -> List:
        """Get default training callbacks."""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                filepath='models/weights/best_classification_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def predict(self, images: np.ndarray) -> np.ndarray:
        """
        Make predictions on images.
        
        Args:
            images: Array of images
            
        Returns:
            Prediction probabilities
        """
        return self.model.predict(images)
    
    def predict_classes(self, images: np.ndarray) -> np.ndarray:
        """
        Predict classes for images.
        
        Args:
            images: Array of images
            
        Returns:
            Predicted class indices
        """
        predictions = self.predict(images)
        return np.argmax(predictions, axis=1)
    
    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict:
        """
        Evaluate model on test dataset.
        
        Args:
            test_dataset: Test dataset
            
        Returns:
            Evaluation metrics
        """
        results = self.model.evaluate(test_dataset, verbose=1)
        
        # Create results dictionary
        metrics_dict = {}
        for i, metric_name in enumerate(self.model.metrics_names):
            metrics_dict[metric_name] = results[i]
        
        return metrics_dict
    
    def save_model(self, filepath: str) -> None:
        """Save the model."""
        self.model.save(filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a saved model."""
        self.model = keras.models.load_model(filepath)
        self.logger.info(f"Model loaded from {filepath}")


def create_classification_model(num_classes: int,
                               input_shape: Tuple[int, int, int] = (224, 224, 3),
                               architecture: str = "efficientnet_b0",
                               pretrained: bool = True,
                               fine_tune_layers: int = 50,
                               dropout_rate: float = 0.3) -> keras.Model:
    """
    Create a food classification model.
    
    Args:
        num_classes: Number of food classes
        input_shape: Input image shape
        architecture: Base architecture
        pretrained: Whether to use pretrained weights
        fine_tune_layers: Number of layers to fine-tune
        dropout_rate: Dropout rate
        
    Returns:
        Keras model
    """
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # Data augmentation layer (applied during training)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    
    # Base model
    if architecture.lower() == "efficientnet_b0":
        base_model = applications.EfficientNetB0(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_tensor=x
        )
    elif architecture.lower() == "resnet50":
        base_model = applications.ResNet50(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_tensor=x
        )
    elif architecture.lower() == "mobilenet_v2":
        base_model = applications.MobileNetV2(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_tensor=x
        )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout_rate / 2)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    # Create model
    model = keras.Model(inputs, outputs)
    
    # Unfreeze top layers for fine-tuning
    if pretrained and fine_tune_layers > 0:
        base_model.trainable = True
        
        # Freeze all layers except the top fine_tune_layers
        for layer in base_model.layers[:-fine_tune_layers]:
            layer.trainable = False
    
    return model


def create_feature_extractor(architecture: str = "efficientnet_b0",
                           input_shape: Tuple[int, int, int] = (224, 224, 3),
                           pretrained: bool = True) -> keras.Model:
    """
    Create a feature extractor model.
    
    Args:
        architecture: Base architecture
        input_shape: Input image shape
        pretrained: Whether to use pretrained weights
        
    Returns:
        Feature extractor model
    """
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # Base model
    if architecture.lower() == "efficientnet_b0":
        base_model = applications.EfficientNetB0(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_tensor=inputs
        )
    elif architecture.lower() == "resnet50":
        base_model = applications.ResNet50(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_tensor=inputs
        )
    elif architecture.lower() == "mobilenet_v2":
        base_model = applications.MobileNetV2(
            weights='imagenet' if pretrained else None,
            include_top=False,
            input_tensor=inputs
        )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    
    # Global average pooling to get feature vector
    x = base_model.output
    features = layers.GlobalAveragePooling2D(name='features')(x)
    
    # Create feature extractor model
    feature_extractor = keras.Model(inputs, features, name='feature_extractor')
    
    return feature_extractor


# Example usage
if __name__ == "__main__":
    # Create a sample model
    classifier = FoodClassifier(
        num_classes=101,  # Food-101 has 101 classes
        architecture="efficientnet_b0"
    )
    
    # Compile model
    classifier.compile_model()
    
    # Print model summary
    classifier.model.summary()
    
    print("Food classification model created successfully!")
