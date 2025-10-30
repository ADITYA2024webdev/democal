# DemoCal Setup Guide

This guide will help you set up and run the DemoCal AI-driven calorie and nutrition estimation system.

## 📋 Prerequisites

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: Minimum 8GB (16GB recommended for training)
- **Storage**: At least 5GB free space
- **GPU**: Optional but recommended for training (CUDA-compatible)

### Operating System Support
- ✅ Windows 10/11
- ✅ macOS 10.15+
- ✅ Ubuntu 18.04+
- ✅ Other Linux distributions

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone <repository-url>
cd democal
```

### 2. Create Virtual Environment
```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Project Structure
```bash
python scripts/download_data.py --dataset sample
```

### 5. Run the Application
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
democal/
├── data/                   # Dataset and data processing
│   ├── raw/               # Raw food images
│   ├── processed/         # Preprocessed data
│   └── nutrition_db/      # Nutritional database
├── models/                # Trained models and architectures
│   ├── classification/    # Food classification models
│   ├── regression/        # Nutritional estimation models
│   └── weights/          # Model weights
├── src/                   # Source code
│   ├── data/             # Data processing utilities
│   ├── models/           # Model definitions
│   ├── training/         # Training scripts
│   ├── inference/        # Inference pipeline
│   └── utils/            # Utility functions
├── api/                   # Backend API
├── frontend/              # Streamlit frontend components
├── tests/                 # Unit and integration tests
├── scripts/               # Utility scripts
├── configs/               # Configuration files
├── docs/                  # Documentation
├── requirements.txt       # Python dependencies
└── app.py                # Main application entry point
```

## 🔧 Configuration

### Basic Configuration
Edit `configs/config.yaml` to customize:

```yaml
# Data Configuration
data:
  image_size: [224, 224]
  batch_size: 32
  validation_split: 0.2

# Model Configuration
model:
  classification:
    architecture: "efficientnet_b0"
    num_classes: 101
    pretrained: true

# Training Configuration
training:
  epochs: 100
  learning_rate: 0.001
  optimizer: "adam"
```

### Environment Variables
Create a `.env` file for sensitive configurations:

```bash
SECRET_KEY=your-secret-key-here
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
```

## 📊 Data Setup

### Option 1: Sample Dataset (Quick Start)
```bash
python scripts/download_data.py --dataset sample
```

This creates a sample directory structure with placeholder files.

### Option 2: Food-101 Dataset (Full Training)
```bash
python scripts/download_data.py --dataset food101
```

Downloads the complete Food-101 dataset (~5GB).

### Option 3: Custom Dataset
1. Create directory structure:
   ```
   data/raw/your_dataset/
   ├── apple/
   │   ├── image1.jpg
   │   └── image2.jpg
   ├── banana/
   │   ├── image1.jpg
   │   └── image2.jpg
   └── ...
   ```

2. Each subdirectory should contain images of that food class
3. Supported formats: JPG, JPEG, PNG, BMP

## 🎯 Training Models

### Train Complete Pipeline
```bash
python scripts/train_model.py --data-dir data/raw/your_dataset
```

### Train Specific Models
```bash
# Classification only
python scripts/train_model.py --data-dir data/raw/your_dataset --model-type classification

# Nutrition estimation only (requires pre-trained classification model)
python scripts/train_model.py --data-dir data/raw/your_dataset --model-type nutrition
```

### Training Options
```bash
python scripts/train_model.py \
    --data-dir data/raw/food-101 \
    --epochs 50 \
    --batch-size 16 \
    --learning-rate 0.0001 \
    --save-dir models/
```

## 🌐 Running the API Server

### Start API Server
```bash
python scripts/run_api.py --host 0.0.0.0 --port 8000
```

### API Endpoints
- **Health Check**: `GET /health`
- **Predict**: `POST /api/v1/predict`
- **Batch Predict**: `POST /api/v1/batch_predict`
- **Search Food**: `GET /api/v1/search_food`
- **Nutrition Info**: `GET /api/v1/nutrition_info`
- **Status**: `GET /api/v1/status`

### Example API Usage
```python
import requests

# Single image prediction
with open('food_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/v1/predict',
        files={'image': f},
        data={'portion_weight': 150}
    )
    result = response.json()
```

## 🧪 Testing

### Run All Tests
```bash
python scripts/run_tests.py
```

### Run Specific Test Types
```bash
# Unit tests only
python scripts/run_tests.py --test-type unit

# API tests only
python scripts/run_tests.py --test-type api

# With coverage report
python scripts/run_tests.py --coverage
```

### Manual Testing
```bash
# Test individual components
python -m pytest tests/test_data.py -v
python -m pytest tests/test_models.py -v
python -m pytest tests/test_api.py -v
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Import Errors
```bash
# Solution: Ensure virtual environment is activated
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows
```

#### 2. CUDA/GPU Issues
```bash
# Check GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Install GPU version if needed
pip install tensorflow-gpu
```

#### 3. Memory Issues During Training
- Reduce batch size in config: `batch_size: 16` or `batch_size: 8`
- Use smaller image size: `image_size: [224, 224]`
- Enable GPU memory growth in training config

#### 4. Model Loading Errors
```bash
# Ensure models exist
ls models/classification/
ls models/regression/

# Retrain if models are missing
python scripts/train_model.py --data-dir data/raw/sample_foods
```

#### 5. Port Already in Use
```bash
# Use different port
python scripts/run_api.py --port 8001
streamlit run app.py --server.port 8502
```

### Getting Help

1. **Check Logs**: Look in `logs/` directory for detailed error messages
2. **Verify Setup**: Run `python scripts/run_tests.py` to check system health
3. **Update Dependencies**: `pip install -r requirements.txt --upgrade`
4. **Reset Environment**: Delete `venv/` and recreate virtual environment

## 📈 Performance Optimization

### For Training
- Use GPU if available
- Increase batch size (if memory allows)
- Use mixed precision training
- Enable data pipeline optimization

### For Inference
- Use TensorFlow Lite for mobile deployment
- Implement model quantization
- Use batch prediction for multiple images
- Cache frequently used models

## 🔒 Security Considerations

### API Security
- Use HTTPS in production
- Implement rate limiting
- Validate file uploads
- Set appropriate CORS policies

### Data Privacy
- Don't log sensitive image data
- Implement data retention policies
- Use secure file storage
- Encrypt sensitive configurations

## 📱 Mobile Deployment

### TensorFlow Lite Conversion
```python
# Convert trained model to TensorFlow Lite
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_saved_model('models/classification/')
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
```

### Mobile App Integration
- Use TensorFlow Lite for on-device inference
- Implement image preprocessing in mobile app
- Consider model quantization for smaller size
- Implement fallback to API for complex cases

## 🚀 Production Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed production deployment instructions.

## 📚 Additional Resources

- [API Documentation](API.md)
- [Model Architecture](MODELS.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [FAQ](FAQ.md)
