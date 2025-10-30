# 🍎 DemoCal - AI-Driven Calorie & Nutrition Estimator

An intelligent system that estimates calories and nutritional values from food images using Deep Learning techniques.

## ✨ Features

- **Food Detection**: Automatically detects food items from images
- **Calorie Estimation**: Provides accurate calorie count estimates
- **Nutritional Analysis**: Predicts protein, fats, and carbohydrates content
- **Deep Learning**: Trained on large food datasets using CNN architectures
- **Real-time Processing**: Supports both real-time and offline modes
- **Web Interface**: User-friendly Streamlit interface for easy interaction

## 📌 Use Cases

- Fitness & Health Applications
- Smart Kitchen Systems
- Diet Monitoring Tools
- Calorie Tracking Applications
- Nutritional Planning Systems

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Backend**: Python, Flask/FastAPI
- **Deep Learning**: TensorFlow/Keras
- **Computer Vision**: OpenCV
- **Model Architecture**: CNN-based food classification & regression
- **Data Processing**: NumPy, Pandas, PIL

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- pip or conda package manager
- GPU support recommended for training (CUDA-compatible)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd democal
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
streamlit run app.py
```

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
├── frontend/              # Streamlit frontend
├── tests/                 # Unit and integration tests
├── notebooks/             # Jupyter notebooks for experimentation
├── configs/               # Configuration files
├── requirements.txt       # Python dependencies
└── app.py                # Main application entry point
```

## 🔬 Model Architecture

### Food Classification Model
- **Base Architecture**: ResNet50/EfficientNet
- **Input**: 224x224 RGB images
- **Output**: Food category probabilities
- **Classes**: 100+ food categories

### Nutritional Estimation Model
- **Architecture**: Multi-output regression
- **Input**: Food features + portion estimation
- **Output**: Calories, Protein, Fats, Carbohydrates

## 📊 Performance Metrics

- **Classification Accuracy**: Target >85%
- **Calorie Estimation Error**: Target <15% MAPE
- **Inference Time**: <2 seconds per image

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Food image datasets from various open sources
- TensorFlow and Keras communities
- Streamlit for the amazing web framework
