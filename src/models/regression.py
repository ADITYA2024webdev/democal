"""Nutrition estimation regression model."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from typing import Tuple, List, Dict, Optional
import logging


class NutritionRegressor:
    """Nutrition estimation regression model."""
    
    def __init__(self,
                 input_features: int = 1280,  # EfficientNetB0 features
                 hidden_units: List[int] = None,
                 output_units: int = 4,  # calories, protein, fat, carbs
                 dropout_rate: float = 0.3,
                 activation: str = "relu"):
        """
        Initialize nutrition regressor.
        
        Args:
            input_features: Number of input features
            hidden_units: List of hidden layer units
            output_units: Number of output units (nutrition values)
            dropout_rate: Dropout rate for regularization
            activation: Activation function for hidden layers
        """
        self.input_features = input_features
        self.hidden_units = hidden_units or [512, 256, 128]
        self.output_units = output_units
        self.dropout_rate = dropout_rate
        self.activation = activation
        
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        # Build model
        self._build_model()
    
    def _build_model(self) -> None:
        """Build the regression model."""
        self.model = create_nutrition_model(
            input_features=self.input_features,
            hidden_units=self.hidden_units,
            output_units=self.output_units,
            dropout_rate=self.dropout_rate,
            activation=self.activation
        )
        
        self.logger.info(f"Built nutrition regression model with {self.output_units} outputs")
    
    def compile_model(self,
                     optimizer: str = "adam",
                     learning_rate: float = 0.001,
                     loss: str = "mse",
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
            metrics = ["mae", "mape"]
        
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
              train_features: np.ndarray,
              train_targets: np.ndarray,
              validation_features: np.ndarray,
              validation_targets: np.ndarray,
              epochs: int = 100,
              batch_size: int = 32,
              callbacks: List = None) -> keras.callbacks.History:
        """
        Train the model.
        
        Args:
            train_features: Training features
            train_targets: Training targets
            validation_features: Validation features
            validation_targets: Validation targets
            epochs: Number of epochs
            batch_size: Batch size
            callbacks: List of callbacks
            
        Returns:
            Training history
        """
        if callbacks is None:
            callbacks = self._get_default_callbacks()
        
        history = self.model.fit(
            train_features,
            train_targets,
            validation_data=(validation_features, validation_targets),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def _get_default_callbacks(self) -> List:
        """Get default training callbacks."""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                filepath='models/weights/best_nutrition_model.h5',
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """
        Make predictions on features.
        
        Args:
            features: Feature array
            
        Returns:
            Predicted nutrition values
        """
        return self.model.predict(features)
    
    def evaluate(self, test_features: np.ndarray, test_targets: np.ndarray) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            test_features: Test features
            test_targets: Test targets
            
        Returns:
            Evaluation metrics
        """
        results = self.model.evaluate(test_features, test_targets, verbose=1)
        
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


def create_nutrition_model(input_features: int = 1280,
                          hidden_units: List[int] = None,
                          output_units: int = 4,
                          dropout_rate: float = 0.3,
                          activation: str = "relu") -> keras.Model:
    """
    Create a nutrition estimation model.
    
    Args:
        input_features: Number of input features
        hidden_units: List of hidden layer units
        output_units: Number of output units
        dropout_rate: Dropout rate
        activation: Activation function
        
    Returns:
        Keras model
    """
    if hidden_units is None:
        hidden_units = [512, 256, 128]
    
    # Input layer
    inputs = keras.Input(shape=(input_features,), name='features')
    
    # Hidden layers
    x = inputs
    for i, units in enumerate(hidden_units):
        x = layers.Dense(units, activation=activation, name=f'dense_{i+1}')(x)
        x = layers.BatchNormalization(name=f'bn_{i+1}')(x)
        x = layers.Dropout(dropout_rate, name=f'dropout_{i+1}')(x)
    
    # Output layer (no activation for regression)
    outputs = layers.Dense(output_units, name='nutrition_outputs')(x)
    
    # Create model
    model = keras.Model(inputs, outputs, name='nutrition_regressor')
    
    return model


class MultiTaskNutritionModel:
    """Multi-task model for food classification and nutrition estimation."""
    
    def __init__(self,
                 num_classes: int,
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 architecture: str = "efficientnet_b0",
                 nutrition_units: List[int] = None,
                 dropout_rate: float = 0.3):
        """
        Initialize multi-task model.
        
        Args:
            num_classes: Number of food classes
            input_shape: Input image shape
            architecture: Base architecture
            nutrition_units: Hidden units for nutrition branch
            dropout_rate: Dropout rate
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.architecture = architecture
        self.nutrition_units = nutrition_units or [512, 256]
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.logger = logging.getLogger(__name__)
        
        # Build model
        self._build_model()
    
    def _build_model(self) -> None:
        """Build the multi-task model."""
        self.model = create_multitask_model(
            num_classes=self.num_classes,
            input_shape=self.input_shape,
            architecture=self.architecture,
            nutrition_units=self.nutrition_units,
            dropout_rate=self.dropout_rate
        )
        
        self.logger.info("Built multi-task model for classification and nutrition estimation")
    
    def compile_model(self,
                     optimizer: str = "adam",
                     learning_rate: float = 0.001,
                     classification_loss: str = "categorical_crossentropy",
                     nutrition_loss: str = "mse",
                     loss_weights: Dict[str, float] = None) -> None:
        """
        Compile the multi-task model.
        
        Args:
            optimizer: Optimizer to use
            learning_rate: Learning rate
            classification_loss: Loss for classification task
            nutrition_loss: Loss for nutrition task
            loss_weights: Weights for different losses
        """
        if loss_weights is None:
            loss_weights = {"classification": 1.0, "nutrition": 1.0}
        
        # Create optimizer
        if optimizer.lower() == "adam":
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        else:
            opt = optimizer
        
        self.model.compile(
            optimizer=opt,
            loss={
                "classification": classification_loss,
                "nutrition": nutrition_loss
            },
            loss_weights=loss_weights,
            metrics={
                "classification": ["accuracy"],
                "nutrition": ["mae", "mape"]
            }
        )
        
        self.logger.info("Multi-task model compiled")


def create_multitask_model(num_classes: int,
                          input_shape: Tuple[int, int, int] = (224, 224, 3),
                          architecture: str = "efficientnet_b0",
                          nutrition_units: List[int] = None,
                          dropout_rate: float = 0.3) -> keras.Model:
    """
    Create a multi-task model for classification and nutrition estimation.
    
    Args:
        num_classes: Number of food classes
        input_shape: Input image shape
        architecture: Base architecture
        nutrition_units: Hidden units for nutrition branch
        dropout_rate: Dropout rate
        
    Returns:
        Multi-task Keras model
    """
    if nutrition_units is None:
        nutrition_units = [512, 256]
    
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # Base model (feature extractor)
    if architecture.lower() == "efficientnet_b0":
        from tensorflow.keras.applications import EfficientNetB0
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_tensor=inputs
        )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    
    # Shared features
    x = base_model.output
    shared_features = layers.GlobalAveragePooling2D(name='shared_features')(x)
    
    # Classification branch
    cls_x = layers.Dense(512, activation='relu', name='cls_dense_1')(shared_features)
    cls_x = layers.BatchNormalization(name='cls_bn_1')(cls_x)
    cls_x = layers.Dropout(dropout_rate, name='cls_dropout_1')(cls_x)
    cls_x = layers.Dense(256, activation='relu', name='cls_dense_2')(cls_x)
    cls_x = layers.Dropout(dropout_rate / 2, name='cls_dropout_2')(cls_x)
    classification_output = layers.Dense(
        num_classes, 
        activation='softmax', 
        name='classification'
    )(cls_x)
    
    # Nutrition branch
    nut_x = shared_features
    for i, units in enumerate(nutrition_units):
        nut_x = layers.Dense(units, activation='relu', name=f'nut_dense_{i+1}')(nut_x)
        nut_x = layers.BatchNormalization(name=f'nut_bn_{i+1}')(nut_x)
        nut_x = layers.Dropout(dropout_rate, name=f'nut_dropout_{i+1}')(nut_x)
    
    nutrition_output = layers.Dense(4, name='nutrition')(nut_x)  # calories, protein, fat, carbs
    
    # Create multi-task model
    model = keras.Model(
        inputs=inputs,
        outputs=[classification_output, nutrition_output],
        name='multitask_food_model'
    )
    
    return model


# Example usage
if __name__ == "__main__":
    # Create nutrition regressor
    regressor = NutritionRegressor(
        input_features=1280,
        hidden_units=[512, 256, 128],
        output_units=4
    )
    
    # Compile model
    regressor.compile_model()
    
    # Print model summary
    regressor.model.summary()
    
    print("Nutrition regression model created successfully!")
