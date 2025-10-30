"""
Simple script to add Indian food items directly to the SQLite database.
"""

import sqlite3
import os
from pathlib import Path


def create_database_if_not_exists():
    """Create the nutrition database if it doesn't exist."""
    db_path = Path("data/nutrition_db/nutrition.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create food_items table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS food_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            category TEXT,
            calories_per_100g REAL,
            protein_per_100g REAL,
            fat_per_100g REAL,
            carbs_per_100g REAL,
            fiber_per_100g REAL,
            sugar_per_100g REAL,
            sodium_per_100g REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create food_categories table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS food_categories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            description TEXT
        )
    ''')
    
    conn.commit()
    conn.close()
    return db_path


def add_food_item(db_path, name, category, calories, protein, fat, carbs, fiber=0, sugar=0, sodium=0):
    """Add a food item to the database."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO food_items 
            (name, category, calories_per_100g, protein_per_100g, 
             fat_per_100g, carbs_per_100g, fiber_per_100g, 
             sugar_per_100g, sodium_per_100g)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (name.lower(), category, calories, protein, fat, carbs, fiber, sugar, sodium))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error adding {name}: {e}")
        return False


def add_category(db_path, name, description=""):
    """Add a food category."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR IGNORE INTO food_categories (name, description)
            VALUES (?, ?)
        ''', (name, description))
        
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error adding category {name}: {e}")
        return False


def main():
    """Add Indian food items to the database."""
    print("🇮🇳 Adding Indian Food Items to DemoCal Database")
    print("=" * 50)
    
    # Create database
    db_path = create_database_if_not_exists()
    print(f"📁 Database: {db_path}")
    
    # Add categories
    categories = [
        ("indian_main_course", "Indian Main Course Dishes"),
        ("indian_curry", "Indian Curry Dishes"),
        ("indian_bread", "Indian Bread and Roti"),
        ("indian_snacks", "Indian Snacks and Appetizers"),
        ("indian_breakfast", "Indian Breakfast Items"),
        ("indian_appetizer", "Indian Appetizers"),
        ("indian_dessert", "Indian Desserts"),
        ("indian_rice", "Indian Rice Dishes")
    ]
    
    for category, description in categories:
        add_category(db_path, category, description)
    
    # Indian food items with nutrition data (per 100g)
    indian_foods = [
        {
            "name": "biryani",
            "category": "indian_rice",
            "calories": 200,
            "protein": 6.5,
            "fat": 8.2,
            "carbs": 28.0,
            "fiber": 1.2,
            "sugar": 2.1,
            "sodium": 380
        },
        {
            "name": "dal_tadka",
            "category": "indian_curry",
            "calories": 120,
            "protein": 8.5,
            "fat": 4.2,
            "carbs": 15.0,
            "fiber": 6.8,
            "sugar": 1.5,
            "sodium": 420
        },
        {
            "name": "roti",
            "category": "indian_bread",
            "calories": 297,
            "protein": 11.0,
            "fat": 3.7,
            "carbs": 58.0,
            "fiber": 11.0,
            "sugar": 2.0,
            "sodium": 18
        },
        {
            "name": "butter_chicken",
            "category": "indian_curry",
            "calories": 180,
            "protein": 15.2,
            "fat": 11.5,
            "carbs": 6.8,
            "fiber": 1.2,
            "sugar": 4.5,
            "sodium": 520
        },
        {
            "name": "samosa",
            "category": "indian_snacks",
            "calories": 308,
            "protein": 6.0,
            "fat": 17.8,
            "carbs": 32.0,
            "fiber": 3.2,
            "sugar": 2.8,
            "sodium": 540
        },
        {
            "name": "masala_dosa",
            "category": "indian_breakfast",
            "calories": 165,
            "protein": 4.2,
            "fat": 6.8,
            "carbs": 24.0,
            "fiber": 2.1,
            "sugar": 1.8,
            "sodium": 280
        },
        {
            "name": "rajma",
            "category": "indian_curry",
            "calories": 140,
            "protein": 9.8,
            "fat": 3.5,
            "carbs": 20.0,
            "fiber": 8.5,
            "sugar": 2.2,
            "sodium": 390
        },
        {
            "name": "paneer_tikka",
            "category": "indian_appetizer",
            "calories": 220,
            "protein": 18.5,
            "fat": 14.2,
            "carbs": 6.5,
            "fiber": 1.0,
            "sugar": 3.8,
            "sodium": 480
        },
        {
            "name": "chole",
            "category": "indian_curry",
            "calories": 150,
            "protein": 8.2,
            "fat": 4.8,
            "carbs": 22.0,
            "fiber": 7.2,
            "sugar": 3.1,
            "sodium": 450
        },
        {
            "name": "idli",
            "category": "indian_breakfast",
            "calories": 58,
            "protein": 2.0,
            "fat": 0.3,
            "carbs": 12.0,
            "fiber": 0.8,
            "sugar": 0.5,
            "sodium": 65
        },
        {
            "name": "naan",
            "category": "indian_bread",
            "calories": 310,
            "protein": 9.0,
            "fat": 7.5,
            "carbs": 52.0,
            "fiber": 2.8,
            "sugar": 3.2,
            "sodium": 520
        },
        {
            "name": "tandoori_chicken",
            "category": "indian_main_course",
            "calories": 150,
            "protein": 28.0,
            "fat": 3.5,
            "carbs": 2.0,
            "fiber": 0.2,
            "sugar": 1.8,
            "sodium": 480
        },
        {
            "name": "palak_paneer",
            "category": "indian_curry",
            "calories": 135,
            "protein": 8.5,
            "fat": 9.2,
            "carbs": 7.8,
            "fiber": 2.5,
            "sugar": 3.2,
            "sodium": 420
        },
        {
            "name": "gulab_jamun",
            "category": "indian_dessert",
            "calories": 387,
            "protein": 6.8,
            "fat": 15.2,
            "carbs": 58.0,
            "fiber": 0.8,
            "sugar": 52.0,
            "sodium": 85
        },
        {
            "name": "aloo_gobi",
            "category": "indian_curry",
            "calories": 95,
            "protein": 3.2,
            "fat": 4.8,
            "carbs": 12.5,
            "fiber": 3.8,
            "sugar": 4.2,
            "sodium": 320
        }
    ]
    
    # Add food items
    success_count = 0
    
    for food in indian_foods:
        success = add_food_item(
            db_path,
            food["name"],
            food["category"],
            food["calories"],
            food["protein"],
            food["fat"],
            food["carbs"],
            food["fiber"],
            food["sugar"],
            food["sodium"]
        )
        
        if success:
            success_count += 1
            print(f"✅ Added: {food['name'].replace('_', ' ').title()}")
            print(f"   Category: {food['category']}")
            print(f"   Calories: {food['calories']} kcal/100g")
            print(f"   Protein: {food['protein']}g | Fat: {food['fat']}g | Carbs: {food['carbs']}g")
            print()
        else:
            print(f"❌ Failed to add: {food['name']}")
    
    print(f"📊 Summary: Successfully added {success_count}/{len(indian_foods)} Indian food items")
    
    # Test the database
    print("\n🔍 Testing database:")
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Count total items
        cursor.execute("SELECT COUNT(*) FROM food_items")
        total_count = cursor.fetchone()[0]
        print(f"Total food items in database: {total_count}")
        
        # Show some Indian items
        cursor.execute("SELECT name, calories_per_100g FROM food_items WHERE category LIKE 'indian%' LIMIT 5")
        items = cursor.fetchall()
        print("\nSample Indian foods:")
        for name, calories in items:
            print(f"  • {name.replace('_', ' ').title()}: {calories} kcal/100g")
        
        conn.close()
        
    except Exception as e:
        print(f"Error testing database: {e}")
    
    if success_count > 0:
        print("\n🎉 Indian food items added successfully!")
        print("\n💡 You can now:")
        print("1. Search for Indian foods in the Streamlit app")
        print("2. Upload images of Indian dishes for analysis")
        print("3. Use the API to get nutrition info")
        print("4. Train models with Indian food images for better recognition")
        print(f"\n🚀 Start the app: streamlit run app.py")
        print(f"🌐 Or use the API: python scripts/run_api.py")
    
    return success_count > 0


if __name__ == "__main__":
    main()
