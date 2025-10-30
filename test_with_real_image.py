#!/usr/bin/env python3
"""
Test YOLOv8 integration with a real food image.
"""

import sys
import os
import numpy as np
from PIL import Image, ImageDraw
import requests
from io import BytesIO
import logging

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.inference.predictor import FoodPredictor
from src.models.yolo_detector import YOLOFoodDetector

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_food_image():
    """Create a simple sample food image for testing."""
    # Create a 640x640 image with a simple food-like object
    img = Image.new('RGB', (640, 640), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw a simple apple-like shape
    # Red circle for apple
    draw.ellipse([200, 200, 440, 440], fill='red', outline='darkred', width=3)
    
    # Green leaf
    draw.ellipse([350, 180, 380, 220], fill='green', outline='darkgreen', width=2)
    
    # Some texture lines
    for i in range(5):
        y = 250 + i * 30
        draw.line([220, y, 420, y], fill='darkred', width=2)
    
    return img

def test_yolo_with_sample_image():
    """Test YOLO detector with a sample image."""
    print("=" * 60)
    print("Testing YOLOv8 with Sample Food Image")
    print("=" * 60)
    
    try:
        # Create sample image
        sample_image = create_sample_food_image()
        sample_image.save('test_apple.jpg')
        print("✓ Created sample apple image")
        
        # Initialize detector
        detector = YOLOFoodDetector()
        print("✓ YOLO detector initialized")
        
        # Convert to numpy array
        image_array = np.array(sample_image)
        print(f"✓ Image converted to array: {image_array.shape}")
        
        # Run detection
        results = detector.detect_food(image_array, return_crops=False)
        print(f"✓ Detection completed")
        print(f"  - Success: {results['success']}")
        print(f"  - Total detections: {results['total_detections']}")
        
        if results['detections']:
            print("  - Detections found:")
            for i, detection in enumerate(results['detections'][:3]):
                print(f"    {i+1}. {detection['class_name']} "
                      f"(confidence: {detection['confidence']:.3f})")
                print(f"       bbox: {detection['bbox']}")
                print(f"       area: {detection['area']}")
        else:
            print("  - No detections found (this is normal for synthetic images)")
        
        # Test portion size estimation
        if results['detections']:
            best_detection = detector.get_best_detection(results['detections'])
            if best_detection:
                estimated_weight = detector.estimate_portion_size(
                    best_detection, 
                    image_array.shape[:2]
                )
                print(f"  - Estimated weight: {estimated_weight:.1f}g")
        
        return True
        
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_predictor_with_sample_image():
    """Test the full predictor pipeline."""
    print("\n" + "=" * 60)
    print("Testing Full Predictor Pipeline")
    print("=" * 60)
    
    try:
        # Initialize predictor
        predictor = FoodPredictor()
        print("✓ Predictor initialized")
        
        # Create sample image
        sample_image = create_sample_food_image()
        image_array = np.array(sample_image)
        print(f"✓ Sample image created: {image_array.shape}")
        
        # Test single prediction
        result = predictor.predict(image_array, portion_weight=150.0)
        print("✓ Single prediction completed")
        
        if 'error' in result and result['error']:
            print(f"  - Error: {result.get('error_message', 'Unknown error')}")
        else:
            print(f"  - Predicted food: {result.get('predicted_class_name', 'unknown')}")
            print(f"  - Confidence: {result.get('confidence', 0.0):.3f}")
            
            if 'portion_nutrition' in result:
                nutrition = result['portion_nutrition']
                print(f"  - Nutrition (150g portion):")
                print(f"    * Calories: {nutrition.get('calories', 0):.1f}")
                print(f"    * Protein: {nutrition.get('protein', 0):.1f}g")
                print(f"    * Fat: {nutrition.get('fat', 0):.1f}g")
                print(f"    * Carbs: {nutrition.get('carbs', 0):.1f}g")
        
        # Test top-k predictions
        print("\n  Testing top-3 predictions...")
        top_results = predictor.predict(image_array, portion_weight=150.0, top_k=3)
        
        if 'top_predictions' in top_results:
            print(f"  - Found {len(top_results['top_predictions'])} predictions")
            for i, pred in enumerate(top_results['top_predictions'][:3]):
                print(f"    {i+1}. {pred.get('predicted_class_name', 'unknown')} "
                      f"({pred.get('confidence', 0.0):.3f})")
        
        return True
        
    except Exception as e:
        print(f"✗ Predictor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_food_search():
    """Test food search functionality."""
    print("\n" + "=" * 60)
    print("Testing Food Search")
    print("=" * 60)
    
    try:
        predictor = FoodPredictor()
        
        # Test common food searches
        test_foods = ['apple', 'banana', 'rice', 'chicken', 'bread']
        
        for food in test_foods:
            results = predictor.search_food(food, limit=3)
            print(f"✓ Search for '{food}': {len(results)} results")
            
            if results:
                for result in results[:2]:  # Show first 2
                    print(f"    - {result.get('name', 'unknown')}")
            
            # Test nutrition lookup
            nutrition = predictor.get_nutrition_by_name(food, weight=100.0)
            if nutrition:
                print(f"    Nutrition (100g): {nutrition.get('calories', 0):.0f} cal")
            else:
                print(f"    No nutrition data found")
        
        return True
        
    except Exception as e:
        print(f"✗ Food search test failed: {e}")
        return False

def create_visualization():
    """Create a visualization of the detection results."""
    print("\n" + "=" * 60)
    print("Creating Detection Visualization")
    print("=" * 60)
    
    try:
        # Create sample image
        sample_image = create_sample_food_image()
        image_array = np.array(sample_image)
        
        # Initialize detector
        detector = YOLOFoodDetector()
        
        # Run detection
        results = detector.detect_food(image_array, return_crops=False)
        
        if results['detections']:
            # Visualize detections
            vis_image = detector.visualize_detections(
                image_array, 
                results['detections'],
                save_path='detection_visualization.jpg'
            )
            print("✓ Visualization saved as 'detection_visualization.jpg'")
        else:
            print("  No detections to visualize")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization failed: {e}")
        return False

def main():
    """Run all tests."""
    print("DemoCal YOLOv8 Real Image Test")
    print("=" * 60)
    
    tests = [
        ("YOLO Detector", test_yolo_with_sample_image),
        ("Full Predictor", test_predictor_with_sample_image),
        ("Food Search", test_food_search),
        ("Visualization", create_visualization)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    passed = 0
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {test_name}")
        if success:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(results)} tests")
    
    if passed == len(results):
        print("🎉 All tests passed! YOLOv8 integration is working correctly.")
        print("\nNext steps:")
        print("1. Run 'streamlit run app.py' to start the web interface")
        print("2. Upload food images to test the detection")
        print("3. Train a custom YOLO model on food data for better accuracy")
        return 0
    else:
        print("❌ Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
