"""Nutritional database management for food items."""

import pandas as pd
import json
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging


class NutritionDatabase:
    """Nutritional database for food items."""
    
    def __init__(self, db_path: str = "data/nutrition_db/nutrition.db"):
        """
        Initialize nutrition database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Initialize database
        self._init_database()
        
        # Load default nutrition data if database is empty
        if self._is_empty():
            self._load_default_data()
    
    def _init_database(self) -> None:
        """Initialize database tables."""
        with sqlite3.connect(self.db_path) as conn:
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
    
    def _is_empty(self) -> bool:
        """Check if database is empty."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM food_items")
            count = cursor.fetchone()[0]
            return count == 0
    
    def _load_default_data(self) -> None:
        """Load default nutritional data."""
        # Sample food data (in a real implementation, this would come from USDA or other databases)
        default_foods = [
            {
                "name": "apple",
                "category": "fruits",
                "calories_per_100g": 52,
                "protein_per_100g": 0.3,
                "fat_per_100g": 0.2,
                "carbs_per_100g": 14,
                "fiber_per_100g": 2.4,
                "sugar_per_100g": 10.4,
                "sodium_per_100g": 1
            },
            {
                "name": "banana",
                "category": "fruits",
                "calories_per_100g": 89,
                "protein_per_100g": 1.1,
                "fat_per_100g": 0.3,
                "carbs_per_100g": 23,
                "fiber_per_100g": 2.6,
                "sugar_per_100g": 12.2,
                "sodium_per_100g": 1
            },
            {
                "name": "chicken_breast",
                "category": "meat",
                "calories_per_100g": 165,
                "protein_per_100g": 31,
                "fat_per_100g": 3.6,
                "carbs_per_100g": 0,
                "fiber_per_100g": 0,
                "sugar_per_100g": 0,
                "sodium_per_100g": 74
            },
            {
                "name": "rice",
                "category": "grains",
                "calories_per_100g": 130,
                "protein_per_100g": 2.7,
                "fat_per_100g": 0.3,
                "carbs_per_100g": 28,
                "fiber_per_100g": 0.4,
                "sugar_per_100g": 0.1,
                "sodium_per_100g": 1
            },
            {
                "name": "broccoli",
                "category": "vegetables",
                "calories_per_100g": 34,
                "protein_per_100g": 2.8,
                "fat_per_100g": 0.4,
                "carbs_per_100g": 7,
                "fiber_per_100g": 2.6,
                "sugar_per_100g": 1.5,
                "sodium_per_100g": 33
            }
        ]
        
        # Insert default categories
        categories = ["fruits", "vegetables", "meat", "grains", "dairy", "nuts", "beverages"]
        for category in categories:
            self.add_category(category)
        
        # Insert default foods
        for food in default_foods:
            self.add_food_item(**food)
        
        self.logger.info(f"Loaded {len(default_foods)} default food items")
    
    def add_food_item(self, 
                     name: str,
                     category: str,
                     calories_per_100g: float,
                     protein_per_100g: float,
                     fat_per_100g: float,
                     carbs_per_100g: float,
                     fiber_per_100g: float = 0,
                     sugar_per_100g: float = 0,
                     sodium_per_100g: float = 0) -> bool:
        """
        Add a food item to the database.
        
        Args:
            name: Food name
            category: Food category
            calories_per_100g: Calories per 100g
            protein_per_100g: Protein per 100g
            fat_per_100g: Fat per 100g
            carbs_per_100g: Carbohydrates per 100g
            fiber_per_100g: Fiber per 100g
            sugar_per_100g: Sugar per 100g
            sodium_per_100g: Sodium per 100g
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO food_items 
                    (name, category, calories_per_100g, protein_per_100g, 
                     fat_per_100g, carbs_per_100g, fiber_per_100g, 
                     sugar_per_100g, sodium_per_100g)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (name.lower(), category, calories_per_100g, protein_per_100g,
                      fat_per_100g, carbs_per_100g, fiber_per_100g,
                      sugar_per_100g, sodium_per_100g))
                conn.commit()
                return True
        except Exception as e:
            self.logger.error(f"Error adding food item {name}: {e}")
            return False
    
    def add_category(self, name: str, description: str = "") -> bool:
        """
        Add a food category.
        
        Args:
            name: Category name
            description: Category description
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR IGNORE INTO food_categories (name, description)
                    VALUES (?, ?)
                ''', (name, description))
                conn.commit()
                return True
        except Exception as e:
            self.logger.error(f"Error adding category {name}: {e}")
            return False
    
    def get_nutrition_info(self, food_name: str) -> Optional[Dict]:
        """
        Get nutritional information for a food item.
        
        Args:
            food_name: Name of the food item
            
        Returns:
            Dictionary with nutritional information or None if not found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT name, category, calories_per_100g, protein_per_100g,
                       fat_per_100g, carbs_per_100g, fiber_per_100g,
                       sugar_per_100g, sodium_per_100g
                FROM food_items
                WHERE name = ?
            ''', (food_name.lower(),))
            
            result = cursor.fetchone()
            if result:
                return {
                    'name': result[0],
                    'category': result[1],
                    'calories_per_100g': result[2],
                    'protein_per_100g': result[3],
                    'fat_per_100g': result[4],
                    'carbs_per_100g': result[5],
                    'fiber_per_100g': result[6],
                    'sugar_per_100g': result[7],
                    'sodium_per_100g': result[8]
                }
            return None
    
    def search_foods(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Search for food items by name.
        
        Args:
            query: Search query
            limit: Maximum number of results
            
        Returns:
            List of matching food items
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT name, category, calories_per_100g, protein_per_100g,
                       fat_per_100g, carbs_per_100g
                FROM food_items
                WHERE name LIKE ?
                LIMIT ?
            ''', (f'%{query.lower()}%', limit))
            
            results = cursor.fetchall()
            return [
                {
                    'name': row[0],
                    'category': row[1],
                    'calories_per_100g': row[2],
                    'protein_per_100g': row[3],
                    'fat_per_100g': row[4],
                    'carbs_per_100g': row[5]
                }
                for row in results
            ]
    
    def get_all_categories(self) -> List[str]:
        """Get all food categories."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM food_categories")
            return [row[0] for row in cursor.fetchall()]
    
    def calculate_nutrition(self, 
                          food_name: str, 
                          weight_grams: float) -> Optional[Dict]:
        """
        Calculate nutritional values for a specific weight.
        
        Args:
            food_name: Name of the food item
            weight_grams: Weight in grams
            
        Returns:
            Dictionary with calculated nutritional values
        """
        nutrition_info = self.get_nutrition_info(food_name)
        if not nutrition_info:
            return None
        
        factor = weight_grams / 100.0
        
        return {
            'food_name': nutrition_info['name'],
            'weight_grams': weight_grams,
            'calories': nutrition_info['calories_per_100g'] * factor,
            'protein': nutrition_info['protein_per_100g'] * factor,
            'fat': nutrition_info['fat_per_100g'] * factor,
            'carbs': nutrition_info['carbs_per_100g'] * factor,
            'fiber': nutrition_info['fiber_per_100g'] * factor,
            'sugar': nutrition_info['sugar_per_100g'] * factor,
            'sodium': nutrition_info['sodium_per_100g'] * factor
        }


# Example usage and testing
if __name__ == "__main__":
    # Initialize database
    db = NutritionDatabase()
    
    # Test search
    results = db.search_foods("apple")
    print("Search results for 'apple':", results)
    
    # Test nutrition calculation
    nutrition = db.calculate_nutrition("apple", 150)
    print("Nutrition for 150g apple:", nutrition)
