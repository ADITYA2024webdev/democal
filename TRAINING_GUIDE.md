# 🍎 DemoCal - Food Detection Training Guide

This guide will help you train a custom YOLO model on your food dataset for accurate food detection and labeling.

## 📋 Table of Contents

1. [Dataset Preparation](#dataset-preparation)
2. [Training the Model](#training-the-model)
3. [Using Your Dataset](#using-your-dataset)
4. [Model Deployment](#model-deployment)
5. [Features](#features)

## 🗂️ Dataset Preparation

### Step 1: Organize Your Dataset

Your food dataset should be organized in the following structure:

```
data/raw_food_images/
├── apple/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── banana/
│   ├── image1.jpg
│   └── ...
├── pizza/
│   └── ...
├── biryani/
│   └── ...
└── ... (more food classes)
```

### Step 2: Run Dataset Preparation Script

```bash
python scripts/prepare_dataset.py --source data/raw_food_images --output data/food_dataset
```

**Options:**
- `--source`: Path to your raw food images directory
- `--output`: Output directory for organized dataset
- `--train-split`: Training set ratio (default: 0.8)
- `--val-split`: Validation set ratio (default: 0.1)

This script will:
- ✅ Create YOLO-compatible directory structure
- ✅ Split dataset into train/val/test sets
- ✅ Generate YOLO format labels
- ✅ Create dataset configuration file
- ✅ Save class names mapping

## 🏋️ Training the Model

### Quick Start Training

```bash
# Train with default settings (YOLOv8 nano, 100 epochs)
python scripts/train_yolo.py --data data/food_dataset/dataset.yaml

# Train with custom settings
python scripts/train_yolo.py \
    --data data/food_dataset/dataset.yaml \
    --model s \
    --epochs 150 \
    --batch 32 \
    --img-size 640
```

### Training Options

| Option | Description | Default | Choices |
|--------|-------------|---------|---------|
| `--data` | Path to dataset YAML | Required | - |
| `--model` | YOLO model size | `n` | n, s, m, l, x |
| `--epochs` | Number of epochs | 100 | Any integer |
| `--batch` | Batch size | 16 | Any integer |
| `--img-size` | Input image size | 640 | 320, 640, 1280 |
| `--device` | Training device | Auto | cuda, cpu |
| `--pretrained` | Use pretrained weights | True | - |
| `--resume` | Resume training | False | - |
| `--validate` | Validate after training | False | - |
| `--deploy` | Save for deployment | False | - |

### Model Sizes

- **nano (n)**: Fastest, smallest, good for real-time applications
- **small (s)**: Balanced speed and accuracy
- **medium (m)**: Better accuracy, slower
- **large (l)**: High accuracy, requires more resources
- **xlarge (x)**: Best accuracy, slowest

### Example Training Commands

```bash
# Fast training for testing (nano model, 50 epochs)
python scripts/train_yolo.py --data data/food_dataset/dataset.yaml --model n --epochs 50

# Production training (small model, 150 epochs, validation)
python scripts/train_yolo.py --data data/food_dataset/dataset.yaml --model s --epochs 150 --validate --deploy

# High accuracy training (medium model, 200 epochs, large batch)
python scripts/train_yolo.py --data data/food_dataset/dataset.yaml --model m --epochs 200 --batch 32 --validate --deploy

# Resume interrupted training
python scripts/train_yolo.py --data data/food_dataset/dataset.yaml --resume
```

## 📊 Using Your Dataset

### Dataset from URL

If you have a dataset from a URL (like the one you provided), follow these steps:

1. **Download the dataset:**
   ```bash
   # The download_dataset.py script is already created
   python download_dataset.py
   ```

2. **Extract the dataset:**
   ```bash
   # If it's a zip file
   unzip food_dataset.zip -d data/raw_food_images
   
   # If it's a tar.gz file
   tar -xzf food_dataset.tar.gz -C data/raw_food_images
   ```

3. **Prepare for training:**
   ```bash
   python scripts/prepare_dataset.py --source data/raw_food_images
   ```

4. **Train the model:**
   ```bash
   python scripts/train_yolo.py --data data/food_dataset/dataset.yaml --deploy
   ```

### Custom Dataset Format

If your dataset has a different structure, you can modify the `prepare_dataset.py` script or manually organize it according to the YOLO format.

## 🚀 Model Deployment

### After Training

Once training is complete, the model will be saved in:
```
runs/detect/food_detection/weights/
├── best.pt      # Best model weights
└── last.pt      # Last epoch weights
```

### Deploy to App

To use your trained model in the DemoCal app:

```bash
# Option 1: Use the --deploy flag during training
python scripts/train_yolo.py --data data/food_dataset/dataset.yaml --deploy

# Option 2: Manually copy the weights
mkdir -p models/yolo
cp runs/detect/food_detection/weights/best.pt models/yolo/food_yolo.pt
```

The app will automatically detect and use your custom model!

### Verify Deployment

1. Restart the Streamlit app:
   ```bash
   streamlit run app.py
   ```

2. Upload a food image

3. The app will now use your custom-trained model for detection!

## ✨ Features

### Food Detection with Labels

The app now includes:

- ✅ **Bounding Box Detection**: Automatically detects food items in images
- ✅ **Label Display**: Shows food names with confidence scores
- ✅ **Multiple Item Detection**: Can detect multiple food items in one image
- ✅ **Visual Annotations**: Color-coded bounding boxes and labels
- ✅ **Confidence Indicators**: 🟢 High, 🟡 Medium, 🔴 Low confidence
- ✅ **Nutrition Estimation**: Automatic calorie and macro calculation
- ✅ **Portion Size Estimation**: Smart weight estimation based on image

### How It Works

1. **Upload Image**: User uploads a food image
2. **YOLO Detection**: YOLOv8 detects all food items
3. **Classification**: Each item is classified with confidence score
4. **Visualization**: Bounding boxes and labels are drawn
5. **Nutrition**: Nutritional information is calculated for each item
6. **Display**: Results shown with interactive visualizations

## 📈 Training Tips

### For Best Results:

1. **Dataset Quality**:
   - Use high-quality, clear images
   - Include various angles and lighting conditions
   - Minimum 100 images per class recommended
   - More data = better accuracy

2. **Training Parameters**:
   - Start with pretrained weights (`--pretrained`)
   - Use larger batch size if GPU memory allows
   - Train for at least 100 epochs
   - Monitor validation metrics

3. **Model Selection**:
   - Use `nano` for real-time applications
   - Use `small` or `medium` for production
   - Use `large` or `xlarge` for maximum accuracy

4. **Data Augmentation**:
   - YOLO automatically applies augmentation
   - Includes rotation, scaling, color jitter
   - Helps model generalize better

## 🔧 Troubleshooting

### Common Issues:

**Issue**: Out of memory during training
- **Solution**: Reduce batch size (`--batch 8` or `--batch 4`)

**Issue**: Low accuracy
- **Solution**: Train longer, use more data, or larger model

**Issue**: Model not detected in app
- **Solution**: Ensure model is at `models/yolo/food_yolo.pt`

**Issue**: Slow inference
- **Solution**: Use smaller model (nano or small)

## 📞 Support

For issues or questions:
1. Check the training logs in `runs/detect/food_detection/`
2. Review validation metrics
3. Ensure dataset is properly formatted

## 🎯 Next Steps

After successful training:

1. ✅ Validate model performance
2. ✅ Deploy to production
3. ✅ Test with real food images
4. ✅ Fine-tune if needed
5. ✅ Share your results!

Happy Training! 🚀

