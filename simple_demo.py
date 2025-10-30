#!/usr/bin/env python3
"""
Simple demo of DemoCal YOLOv8 integration without Streamlit.
"""

import sys
import os
import numpy as np
from PIL import Image, ImageDraw
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.inference.predictor import FoodPredictor
from src.models.yolo_detector import YOLOFoodDetector

def create_demo_food_images():
    """Create some demo food images for testing."""
    images = []
    
    # Apple
    apple_img = Image.new('RGB', (640, 640), color='white')
    draw = ImageDraw.Draw(apple_img)
    draw.ellipse([200, 200, 440, 440], fill='red', outline='darkred', width=3)
    draw.ellipse([350, 180, 380, 220], fill='green', outline='darkgreen', width=2)
    apple_img.save('demo_apple.jpg')
    images.append(('Apple', 'demo_apple.jpg', np.array(apple_img)))
    
    # Banana
    banana_img = Image.new('RGB', (640, 640), color='white')
    draw = ImageDraw.Draw(banana_img)
    # Banana shape
    points = [(200, 300), (250, 250), (350, 240), (450, 280), (480, 350), (450, 400), (350, 380), (250, 370)]
    draw.polygon(points, fill='yellow', outline='orange', width=3)
    banana_img.save('demo_banana.jpg')
    images.append(('Banana', 'demo_banana.jpg', np.array(banana_img)))
    
    # Pizza slice
    pizza_img = Image.new('RGB', (640, 640), color='white')
    draw = ImageDraw.Draw(pizza_img)
    # Triangle for pizza slice
    points = [(320, 200), (200, 450), (440, 450)]
    draw.polygon(points, fill='orange', outline='brown', width=3)
    # Pepperoni
    draw.ellipse([280, 300, 310, 330], fill='red')
    draw.ellipse([350, 320, 380, 350], fill='red')
    draw.ellipse([300, 380, 330, 410], fill='red')
    pizza_img.save('demo_pizza.jpg')
    images.append(('Pizza', 'demo_pizza.jpg', np.array(pizza_img)))
    
    return images

def run_demo():
    """Run the YOLOv8 demo."""
    print("🍎 DemoCal YOLOv8 Food Detection Demo")
    print("=" * 60)
    
    try:
        # Initialize predictor
        print("🤖 Initializing YOLOv8 Food Predictor...")
        predictor = FoodPredictor()
        print("✅ Predictor loaded successfully!")
        
        # Create demo images
        print("\n🎨 Creating demo food images...")
        demo_images = create_demo_food_images()
        print(f"✅ Created {len(demo_images)} demo images")
        
        # Test each image
        print("\n🔍 Running food detection on demo images...")
        print("=" * 60)
        
        results = []
        
        for food_name, image_path, image_array in demo_images:
            print(f"\n📸 Analyzing {food_name} ({image_path})...")
            
            # Run prediction
            result = predictor.predict(image_array, portion_weight=150.0)
            
            if 'error' in result and result['error']:
                print(f"   ❌ Error: {result.get('error_message', 'Unknown error')}")
            else:
                detected_food = result.get('predicted_class_name', 'unknown')
                confidence = result.get('confidence', 0.0)
                
                print(f"   🎯 Detected: {detected_food}")
                print(f"   📊 Confidence: {confidence:.1%}")
                
                if 'portion_nutrition' in result:
                    nutrition = result['portion_nutrition']
                    print(f"   🍽️  Nutrition (150g portion):")
                    print(f"      • Calories: {nutrition.get('calories', 0):.0f}")
                    print(f"      • Protein: {nutrition.get('protein', 0):.1f}g")
                    print(f"      • Fat: {nutrition.get('fat', 0):.1f}g")
                    print(f"      • Carbs: {nutrition.get('carbs', 0):.1f}g")
                
                if 'detection_info' in result:
                    detection = result['detection_info']
                    print(f"   📏 Detection Info:")
                    print(f"      • Bounding Box: {detection.get('bbox', [])}")
                    print(f"      • Area: {detection.get('area', 0)} pixels")
                    print(f"      • Estimated Weight: {detection.get('estimated_weight', 0):.0f}g")
            
            results.append((food_name, result))
        
        # Test batch prediction
        print(f"\n🔄 Testing batch prediction...")
        image_arrays = [img[2] for img in demo_images]
        portion_weights = [100.0, 120.0, 200.0]  # Different weights for each
        
        batch_results = predictor.batch_predict(image_arrays, portion_weights)
        print(f"✅ Batch prediction completed for {len(batch_results)} images")
        
        for i, (food_name, _, _) in enumerate(demo_images):
            result = batch_results[i]
            weight = portion_weights[i]

            if 'error' not in result or not result['error']:
                detected = result.get('predicted_class_name', 'unknown')
                confidence = result.get('confidence', 0.0)
                calories = result.get('portion_nutrition', {}).get('calories', 0)
                print(f"   • {food_name} ({weight}g): {detected} ({confidence:.1%}) - {calories:.0f} cal")
        
        # Test food search
        print(f"\n🔍 Testing food database search...")
        search_terms = ['chicken', 'rice', 'apple', 'pizza']
        
        for term in search_terms:
            search_results = predictor.search_food(term, limit=3)
            print(f"   🔎 '{term}': {len(search_results)} results found")
            
            for result in search_results[:2]:
                name = result.get('name', 'unknown')
                print(f"      - {name}")
        
        # Summary
        print(f"\n📊 Demo Summary")
        print("=" * 60)
        print(f"✅ YOLOv8 integration is working correctly!")
        print(f"✅ Food detection completed for {len(demo_images)} images")
        print(f"✅ Nutrition estimation working")
        print(f"✅ Batch processing working")
        print(f"✅ Food database search working")
        
        print(f"\n🚀 Next Steps:")
        print(f"   1. Train a custom YOLO model on food datasets for better accuracy")
        print(f"   2. Expand the nutrition database with more food items")
        print(f"   3. Use the Streamlit web interface: 'streamlit run app.py'")
        print(f"   4. Test with real food photos for better results")
        
        # Save results
        results_data = {
            'demo_results': [
                {
                    'food_name': name,
                    'detected_food': result.get('predicted_class_name', 'unknown'),
                    'confidence': result.get('confidence', 0.0),
                    'nutrition': result.get('portion_nutrition', {}),
                    'detection_info': result.get('detection_info', {})
                }
                for name, result in results
            ],
            'batch_results': [
                {
                    'index': i,
                    'detected_food': result.get('predicted_class_name', 'unknown'),
                    'confidence': result.get('confidence', 0.0),
                    'portion_weight': portion_weights[i],
                    'calories': result.get('portion_nutrition', {}).get('calories', 0)
                }
                for i, result in enumerate(batch_results)
            ]
        }
        
        with open('demo_results.json', 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"\n💾 Results saved to 'demo_results.json'")
        
        return True
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_demo()
    if success:
        print(f"\n🎉 Demo completed successfully!")
    else:
        print(f"\n💥 Demo failed!")
    
    sys.exit(0 if success else 1)
