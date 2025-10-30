"""
Script to add Indian food items to the DemoCal nutrition database.
"""

import sys
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from data.nutrition_db import NutritionDatabase


def add_indian_foods():
    """Add popular Indian food items to the database."""
    
    # Initialize database
    db = NutritionDatabase()
    
    # Popular Indian foods with nutrition data (per 100g)
    indian_foods = [
        {
            "name": "biryani",
            "category": "indian_main_course",
            "calories_per_100g": 200,
            "protein_per_100g": 6.5,
            "fat_per_100g": 8.2,
            "carbs_per_100g": 28.0,
            "fiber_per_100g": 1.2,
            "sugar_per_100g": 2.1,
            "sodium_per_100g": 380
        },
        {
            "name": "dal_tadka",
            "category": "indian_curry",
            "calories_per_100g": 120,
            "protein_per_100g": 8.5,
            "fat_per_100g": 4.2,
            "carbs_per_100g": 15.0,
            "fiber_per_100g": 6.8,
            "sugar_per_100g": 1.5,
            "sodium_per_100g": 420
        },
        {
            "name": "roti",
            "category": "indian_bread",
            "calories_per_100g": 297,
            "protein_per_100g": 11.0,
            "fat_per_100g": 3.7,
            "carbs_per_100g": 58.0,
            "fiber_per_100g": 11.0,
            "sugar_per_100g": 2.0,
            "sodium_per_100g": 18
        },
        {
            "name": "butter_chicken",
            "category": "indian_curry",
            "calories_per_100g": 180,
            "protein_per_100g": 15.2,
            "fat_per_100g": 11.5,
            "carbs_per_100g": 6.8,
            "fiber_per_100g": 1.2,
            "sugar_per_100g": 4.5,
            "sodium_per_100g": 520
        },
        {
            "name": "samosa",
            "category": "indian_snacks",
            "calories_per_100g": 308,
            "protein_per_100g": 6.0,
            "fat_per_100g": 17.8,
            "carbs_per_100g": 32.0,
            "fiber_per_100g": 3.2,
            "sugar_per_100g": 2.8,
            "sodium_per_100g": 540
        },
        {
            "name": "masala_dosa",
            "category": "indian_breakfast",
            "calories_per_100g": 165,
            "protein_per_100g": 4.2,
            "fat_per_100g": 6.8,
            "carbs_per_100g": 24.0,
            "fiber_per_100g": 2.1,
            "sugar_per_100g": 1.8,
            "sodium_per_100g": 280
        },
        {
            "name": "rajma",
            "category": "indian_curry",
            "calories_per_100g": 140,
            "protein_per_100g": 9.8,
            "fat_per_100g": 3.5,
            "carbs_per_100g": 20.0,
            "fiber_per_100g": 8.5,
            "sugar_per_100g": 2.2,
            "sodium_per_100g": 390
        },
        {
            "name": "paneer_tikka",
            "category": "indian_appetizer",
            "calories_per_100g": 220,
            "protein_per_100g": 18.5,
            "fat_per_100g": 14.2,
            "carbs_per_100g": 6.5,
            "fiber_per_100g": 1.0,
            "sugar_per_100g": 3.8,
            "sodium_per_100g": 480
        },
        {
            "name": "chole",
            "category": "indian_curry",
            "calories_per_100g": 150,
            "protein_per_100g": 8.2,
            "fat_per_100g": 4.8,
            "carbs_per_100g": 22.0,
            "fiber_per_100g": 7.2,
            "sugar_per_100g": 3.1,
            "sodium_per_100g": 450
        },
        {
            "name": "idli",
            "category": "indian_breakfast",
            "calories_per_100g": 58,
            "protein_per_100g": 2.0,
            "fat_per_100g": 0.3,
            "carbs_per_100g": 12.0,
            "fiber_per_100g": 0.8,
            "sugar_per_100g": 0.5,
            "sodium_per_100g": 65
        }
    ]
    
    # Add categories first
    categories = ["indian_main_course", "indian_curry", "indian_bread", "indian_snacks", 
                 "indian_breakfast", "indian_appetizer"]
    
    for category in categories:
        db.add_category(category, f"Indian {category.replace('indian_', '').replace('_', ' ').title()}")
    
    # Add food items
    success_count = 0
    
    print("🇮🇳 Adding Indian Food Items to DemoCal Database")
    print("=" * 50)
    
    for food in indian_foods:
        success = db.add_food_item(**food)
        
        if success:
            success_count += 1
            print(f"✅ Added: {food['name'].replace('_', ' ').title()}")
            print(f"   Category: {food['category']}")
            print(f"   Calories: {food['calories_per_100g']} kcal/100g")
            print(f"   Protein: {food['protein_per_100g']}g | Fat: {food['fat_per_100g']}g | Carbs: {food['carbs_per_100g']}g")
            print()
        else:
            print(f"❌ Failed to add: {food['name']}")
    
    print(f"📊 Summary: Successfully added {success_count}/{len(indian_foods)} Indian food items")
    
    # Test search functionality
    print("\n🔍 Testing search functionality:")
    search_results = db.search_foods("biryani")
    if search_results:
        print(f"Found: {search_results[0]['name']} - {search_results[0]['calories_per_100g']} kcal/100g")
    
    # Test nutrition calculation
    print("\n🍛 Sample nutrition calculation for 200g Biryani:")
    nutrition = db.calculate_nutrition("biryani", 200)
    if nutrition:
        print(f"Calories: {nutrition['calories']} kcal")
        print(f"Protein: {nutrition['protein']}g")
        print(f"Fat: {nutrition['fat']}g")
        print(f"Carbs: {nutrition['carbs']}g")
    
    return success_count == len(indian_foods)


if __name__ == "__main__":
    print("🍛 DemoCal Indian Food Database Setup")
    print("Adding popular Indian dishes...")
    print()
    
    success = add_indian_foods()
    
    if success:
        print("\n🎉 All Indian food items added successfully!")
        print("\n💡 You can now:")
        print("1. Search for Indian foods in the Streamlit app")
        print("2. Upload images of Indian dishes for analysis")
        print("3. Use the API to get nutrition info: /api/v1/search_food?q=biryani")
        print("4. Train models with Indian food images for better recognition")
    else:
        print("\n⚠️ Some items may not have been added. Check the output above.")
    
    print(f"\n🚀 Start the app: streamlit run app.py")
    print(f"🌐 Or use the API: python scripts/run_api.py")
