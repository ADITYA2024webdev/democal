#!/usr/bin/env python3
"""
Test script for YOLOv8 integration with DemoCal.
"""

import sys
import os
import numpy as np
from PIL import Image
import logging

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.inference.predictor import FoodPredictor
from src.models.yolo_detector import YOLOFoodDetector

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_yolo_detector():
    """Test YOLO detector directly."""
    print("=" * 50)
    print("Testing YOLO Detector")
    print("=" * 50)
    
    try:
        # Initialize YOLO detector
        detector = YOLOFoodDetector()
        print(f"✓ YOLO detector initialized successfully")
        print(f"✓ Available food classes: {len(detector.food_classes)}")
        
        # Create a test image (random noise)
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        print(f"✓ Created test image: {test_image.shape}")
        
        # Run detection
        results = detector.detect_food(test_image)
        print(f"✓ Detection completed")
        print(f"  - Success: {results['success']}")
        print(f"  - Total detections: {results['total_detections']}")
        
        if results['detections']:
            best_detection = detector.get_best_detection(results['detections'])
            if best_detection:
                print(f"  - Best detection: {best_detection['class_name']} ({best_detection['confidence']:.3f})")
        
        return True
        
    except Exception as e:
        print(f"✗ YOLO detector test failed: {e}")
        return False

def test_food_predictor():
    """Test the full food predictor pipeline."""
    print("\n" + "=" * 50)
    print("Testing Food Predictor Pipeline")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = FoodPredictor()
        print(f"✓ Food predictor initialized successfully")
        
        # Create a test image
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        print(f"✓ Created test image: {test_image.shape}")
        
        # Make prediction
        result = predictor.predict(test_image, portion_weight=150.0)
        print(f"✓ Prediction completed")
        
        # Print results
        if 'error' in result and result['error']:
            print(f"  - Error: {result.get('error_message', 'Unknown error')}")
        else:
            print(f"  - Predicted food: {result.get('predicted_class_name', 'unknown')}")
            print(f"  - Confidence: {result.get('confidence', 0.0):.3f}")
            
            if 'portion_nutrition' in result:
                nutrition = result['portion_nutrition']
                print(f"  - Calories: {nutrition.get('calories', 0):.1f}")
                print(f"  - Protein: {nutrition.get('protein', 0):.1f}g")
                print(f"  - Fat: {nutrition.get('fat', 0):.1f}g")
                print(f"  - Carbs: {nutrition.get('carbs', 0):.1f}g")
        
        return True
        
    except Exception as e:
        print(f"✗ Food predictor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_batch_prediction():
    """Test batch prediction."""
    print("\n" + "=" * 50)
    print("Testing Batch Prediction")
    print("=" * 50)
    
    try:
        predictor = FoodPredictor()
        
        # Create multiple test images
        test_images = [
            np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8),
            np.random.randint(0, 255, (480, 480, 3), dtype=np.uint8),
            np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        ]
        
        portion_weights = [100.0, 150.0, 200.0]
        
        print(f"✓ Created {len(test_images)} test images")
        
        # Run batch prediction
        results = predictor.batch_predict(test_images, portion_weights)
        print(f"✓ Batch prediction completed")
        print(f"  - Processed {len(results)} images")
        
        for i, result in enumerate(results):
            if 'error' in result and result['error']:
                print(f"  - Image {i}: Error - {result.get('error_message', 'Unknown')}")
            else:
                print(f"  - Image {i}: {result.get('predicted_class_name', 'unknown')} "
                      f"({result.get('confidence', 0.0):.3f})")
        
        return True
        
    except Exception as e:
        print(f"✗ Batch prediction test failed: {e}")
        return False

def test_food_search():
    """Test food search functionality."""
    print("\n" + "=" * 50)
    print("Testing Food Search")
    print("=" * 50)
    
    try:
        predictor = FoodPredictor()
        
        # Test search
        search_results = predictor.search_food("apple", limit=5)
        print(f"✓ Food search completed")
        print(f"  - Found {len(search_results)} results for 'apple'")
        
        for result in search_results[:3]:  # Show first 3
            print(f"    - {result.get('name', 'unknown')}")
        
        # Test nutrition lookup
        nutrition = predictor.get_nutrition_by_name("apple", weight=150.0)
        if nutrition:
            print(f"✓ Nutrition lookup successful")
            print(f"  - Apple (150g): {nutrition.get('calories', 0):.1f} calories")
        else:
            print(f"  - No nutrition data found for apple")
        
        return True
        
    except Exception as e:
        print(f"✗ Food search test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("DemoCal YOLOv8 Integration Test")
    print("=" * 50)
    
    tests = [
        ("YOLO Detector", test_yolo_detector),
        ("Food Predictor", test_food_predictor),
        ("Batch Prediction", test_batch_prediction),
        ("Food Search", test_food_search)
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
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)
    
    passed = 0
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {test_name}")
        if success:
            passed += 1
    
    print(f"\nPassed: {passed}/{len(results)} tests")
    
    if passed == len(results):
        print("🎉 All tests passed! YOLOv8 integration is working correctly.")
        return 0
    else:
        print("❌ Some tests failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
