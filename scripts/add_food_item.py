"""
Script to add new food items to the DemoCal nutrition database.
"""

import sys
import argparse
from pathlib import Path

# Add src to Python path
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))

from data.nutrition_db import NutritionDatabase


def add_food_item(name, category, calories, protein, fat, carbs, fiber=0, sugar=0, sodium=0):
    """Add a single food item to the database."""
    db = NutritionDatabase()
    
    success = db.add_food_item(
        name=name.lower(),
        category=category,
        calories_per_100g=calories,
        protein_per_100g=protein,
        fat_per_100g=fat,
        carbs_per_100g=carbs,
        fiber_per_100g=fiber,
        sugar_per_100g=sugar,
        sodium_per_100g=sodium
    )
    
    if success:
        print(f"✅ Successfully added '{name}' to the database")
        
        # Verify by retrieving the item
        info = db.get_nutrition_info(name.lower())
        if info:
            print(f"📊 Nutrition per 100g:")
            print(f"   Calories: {info['calories_per_100g']} kcal")
            print(f"   Protein: {info['protein_per_100g']} g")
            print(f"   Fat: {info['fat_per_100g']} g")
            print(f"   Carbs: {info['carbs_per_100g']} g")
    else:
        print(f"❌ Failed to add '{name}' to the database")
    
    return success


def add_multiple_foods(csv_file):
    """Add multiple food items from a CSV file."""
    import pandas as pd
    
    try:
        df = pd.read_csv(csv_file)
        required_columns = ['name', 'category', 'calories_per_100g', 'protein_per_100g', 'fat_per_100g', 'carbs_per_100g']
        
        if not all(col in df.columns for col in required_columns):
            print(f"❌ CSV file must contain columns: {required_columns}")
            return False
        
        db = NutritionDatabase()
        success_count = 0
        
        for _, row in df.iterrows():
            success = db.add_food_item(
                name=row['name'].lower(),
                category=row['category'],
                calories_per_100g=row['calories_per_100g'],
                protein_per_100g=row['protein_per_100g'],
                fat_per_100g=row['fat_per_100g'],
                carbs_per_100g=row['carbs_per_100g'],
                fiber_per_100g=row.get('fiber_per_100g', 0),
                sugar_per_100g=row.get('sugar_per_100g', 0),
                sodium_per_100g=row.get('sodium_per_100g', 0)
            )
            
            if success:
                success_count += 1
                print(f"✅ Added: {row['name']}")
            else:
                print(f"❌ Failed to add: {row['name']}")
        
        print(f"\n📊 Summary: {success_count}/{len(df)} food items added successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error processing CSV file: {e}")
        return False


def interactive_add():
    """Interactive mode to add a food item."""
    print("🍎 Interactive Food Item Addition")
    print("=" * 40)
    
    try:
        name = input("Food name: ").strip()
        category = input("Category (e.g., fruits, vegetables, meat): ").strip()
        calories = float(input("Calories per 100g: "))
        protein = float(input("Protein per 100g (grams): "))
        fat = float(input("Fat per 100g (grams): "))
        carbs = float(input("Carbohydrates per 100g (grams): "))
        
        # Optional nutrients
        fiber = input("Fiber per 100g (grams) [optional, press Enter to skip]: ").strip()
        fiber = float(fiber) if fiber else 0
        
        sugar = input("Sugar per 100g (grams) [optional, press Enter to skip]: ").strip()
        sugar = float(sugar) if sugar else 0
        
        sodium = input("Sodium per 100g (mg) [optional, press Enter to skip]: ").strip()
        sodium = float(sodium) if sodium else 0
        
        print(f"\n📋 Review Information:")
        print(f"Name: {name}")
        print(f"Category: {category}")
        print(f"Calories: {calories} kcal/100g")
        print(f"Protein: {protein} g/100g")
        print(f"Fat: {fat} g/100g")
        print(f"Carbs: {carbs} g/100g")
        if fiber > 0:
            print(f"Fiber: {fiber} g/100g")
        if sugar > 0:
            print(f"Sugar: {sugar} g/100g")
        if sodium > 0:
            print(f"Sodium: {sodium} mg/100g")
        
        confirm = input("\nAdd this food item? (y/n): ").strip().lower()
        
        if confirm == 'y':
            return add_food_item(name, category, calories, protein, fat, carbs, fiber, sugar, sodium)
        else:
            print("❌ Food item not added")
            return False
            
    except ValueError as e:
        print(f"❌ Invalid input: {e}")
        return False
    except KeyboardInterrupt:
        print("\n❌ Operation cancelled")
        return False


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Add food items to DemoCal nutrition database")
    parser.add_argument("--name", type=str, help="Food name")
    parser.add_argument("--category", type=str, help="Food category")
    parser.add_argument("--calories", type=float, help="Calories per 100g")
    parser.add_argument("--protein", type=float, help="Protein per 100g (grams)")
    parser.add_argument("--fat", type=float, help="Fat per 100g (grams)")
    parser.add_argument("--carbs", type=float, help="Carbohydrates per 100g (grams)")
    parser.add_argument("--fiber", type=float, default=0, help="Fiber per 100g (grams)")
    parser.add_argument("--sugar", type=float, default=0, help="Sugar per 100g (grams)")
    parser.add_argument("--sodium", type=float, default=0, help="Sodium per 100g (mg)")
    parser.add_argument("--csv", type=str, help="CSV file with multiple food items")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    
    args = parser.parse_args()
    
    if args.csv:
        # Add from CSV file
        print(f"📁 Adding food items from CSV: {args.csv}")
        success = add_multiple_foods(args.csv)
        return 0 if success else 1
    
    elif args.interactive:
        # Interactive mode
        success = interactive_add()
        return 0 if success else 1
    
    elif args.name and args.category and args.calories is not None and args.protein is not None and args.fat is not None and args.carbs is not None:
        # Command line arguments
        success = add_food_item(
            args.name, args.category, args.calories, 
            args.protein, args.fat, args.carbs,
            args.fiber, args.sugar, args.sodium
        )
        return 0 if success else 1
    
    else:
        # Show help and run interactive mode
        print("🍎 DemoCal Food Item Addition Tool")
        print("=" * 40)
        print("Choose an option:")
        print("1. Use command line arguments")
        print("2. Use CSV file")
        print("3. Interactive mode")
        print()
        parser.print_help()
        print()
        
        choice = input("Enter choice (1/2/3) or press Enter for interactive mode: ").strip()
        
        if choice == "3" or choice == "":
            return 0 if interactive_add() else 1
        else:
            return 1


if __name__ == "__main__":
    exit(main())
