"""Configuration management utilities for DemoCal."""

import yaml
import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration manager for DemoCal application."""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to the configuration YAML file
        """
        self.config_path = Path(config_path)
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            # Check if file exists
            if not self.config_path.exists():
                # Try to find it relative to the project root
                project_root = Path(__file__).parent.parent.parent
                alt_config_path = project_root / "configs" / "config.yaml"
                if alt_config_path.exists():
                    self.config_path = alt_config_path
                else:
                    # Return default config if file not found
                    print(f"Warning: Config file not found at {self.config_path}, using defaults")
                    return self._get_default_config()

            with open(self.config_path, 'r', encoding='utf-8') as file:
                config = yaml.safe_load(file)
            return config if config else self._get_default_config()
        except yaml.YAMLError as e:
            print(f"Error parsing config file: {e}, using defaults")
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'model': {
                'yolo_model_path': 'yolov8n.pt',
                'confidence_threshold': 0.25,
                'iou_threshold': 0.45
            },
            'inference': {
                'confidence_threshold': 0.25,
                'max_predictions': 5
            },
            'data': {
                'image_size': 640,
                'batch_size': 16
            },
            'paths': {
                'models_dir': 'models',
                'data_dir': 'data',
                'output_dir': 'outputs'
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation, e.g., 'model.classification.architecture')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: str = None) -> None:
        """
        Save configuration to file.
        
        Args:
            path: Optional path to save to (defaults to original config path)
        """
        save_path = Path(path) if path else self.config_path
        
        with open(save_path, 'w') as file:
            yaml.dump(self._config, file, default_flow_style=False, indent=2)
    
    @property
    def data(self) -> Dict[str, Any]:
        """Get data configuration."""
        return self.get('data', {})
    
    @property
    def model(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self.get('model', {})
    
    @property
    def training(self) -> Dict[str, Any]:
        """Get training configuration."""
        return self.get('training', {})
    
    @property
    def inference(self) -> Dict[str, Any]:
        """Get inference configuration."""
        return self.get('inference', {})
    
    @property
    def api(self) -> Dict[str, Any]:
        """Get API configuration."""
        return self.get('api', {})
    
    @property
    def streamlit(self) -> Dict[str, Any]:
        """Get Streamlit configuration."""
        return self.get('streamlit', {})


# Global configuration instance
config = Config()


def get_config() -> Config:
    """Get global configuration instance."""
    return config


def setup_directories(config: Config) -> None:
    """Create necessary directories based on configuration."""
    directories = [
        config.get('paths.models_dir', 'models'),
        config.get('paths.logs_dir', 'logs'),
        config.get('paths.temp_dir', 'temp'),
        config.get('data.raw_data_path', 'data/raw'),
        config.get('data.processed_data_path', 'data/processed'),
        config.get('data.nutrition_db_path', 'data/nutrition_db'),
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Test configuration loading
    cfg = get_config()
    print("Configuration loaded successfully!")
    print(f"Model architecture: {cfg.get('model.classification.architecture')}")
    print(f"Batch size: {cfg.get('data.batch_size')}")
    
    # Setup directories
    setup_directories(cfg)
