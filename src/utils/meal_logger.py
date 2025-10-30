"""
Daily meal logging and tracking system.
Stores meals, calculates daily totals, and manages meal history.
"""

import json
import sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd


class MealLogger:
    """Log and track daily meals with nutritional information."""
    
    def __init__(self, db_path: str = "data/meal_log.db"):
        """
        Initialize meal logger.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Meals table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS meals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                meal_type TEXT NOT NULL,
                food_name TEXT NOT NULL,
                calories REAL NOT NULL,
                protein REAL NOT NULL,
                fat REAL NOT NULL,
                carbs REAL NOT NULL,
                weight_grams REAL NOT NULL,
                cooking_method TEXT,
                confidence REAL,
                image_path TEXT,
                notes TEXT
            )
        ''')
        
        # Daily goals table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS daily_goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL UNIQUE,
                target_calories REAL NOT NULL,
                target_protein REAL,
                target_fat REAL,
                target_carbs REAL
            )
        ''')
        
        # User profile table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                age INTEGER,
                gender TEXT,
                weight_kg REAL,
                height_cm REAL,
                activity_level TEXT,
                goal TEXT,
                bmr REAL,
                tdee REAL,
                target_calories REAL,
                updated_at TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def log_meal(self,
                 food_name: str,
                 calories: float,
                 protein: float,
                 fat: float,
                 carbs: float,
                 weight_grams: float,
                 meal_type: str = "snack",
                 cooking_method: Optional[str] = None,
                 confidence: Optional[float] = None,
                 image_path: Optional[str] = None,
                 notes: Optional[str] = None,
                 meal_date: Optional[date] = None) -> int:
        """
        Log a meal to the database.
        
        Args:
            food_name: Name of the food
            calories: Calories in the meal
            protein: Protein in grams
            fat: Fat in grams
            carbs: Carbs in grams
            weight_grams: Weight of the portion
            meal_type: Type of meal (breakfast, lunch, dinner, snack)
            cooking_method: Cooking method used
            confidence: Detection confidence (if from AI)
            image_path: Path to food image
            notes: Additional notes
            meal_date: Date of the meal (defaults to today)
            
        Returns:
            ID of the logged meal
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        meal_date = meal_date or date.today()
        timestamp = datetime.now().isoformat()
        
        cursor.execute('''
            INSERT INTO meals (date, timestamp, meal_type, food_name, calories, 
                             protein, fat, carbs, weight_grams, cooking_method, 
                             confidence, image_path, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (str(meal_date), timestamp, meal_type, food_name, calories,
              protein, fat, carbs, weight_grams, cooking_method,
              confidence, image_path, notes))
        
        meal_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return meal_id
    
    def get_daily_summary(self, target_date: Optional[date] = None) -> Dict:
        """
        Get summary of meals for a specific day.
        
        Args:
            target_date: Date to get summary for (defaults to today)
            
        Returns:
            Dictionary with daily summary
        """
        target_date = target_date or date.today()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get all meals for the day
        cursor.execute('''
            SELECT meal_type, food_name, calories, protein, fat, carbs, 
                   weight_grams, cooking_method, timestamp
            FROM meals
            WHERE date = ?
            ORDER BY timestamp
        ''', (str(target_date),))
        
        meals = cursor.fetchall()
        
        # Calculate totals
        total_calories = sum(meal[2] for meal in meals)
        total_protein = sum(meal[3] for meal in meals)
        total_fat = sum(meal[4] for meal in meals)
        total_carbs = sum(meal[5] for meal in meals)
        
        # Get daily goal
        cursor.execute('''
            SELECT target_calories, target_protein, target_fat, target_carbs
            FROM daily_goals
            WHERE date = ?
        ''', (str(target_date),))
        
        goal = cursor.fetchone()
        
        conn.close()
        
        # Format meals
        meals_list = []
        for meal in meals:
            meals_list.append({
                'meal_type': meal[0],
                'food_name': meal[1],
                'calories': meal[2],
                'protein': meal[3],
                'fat': meal[4],
                'carbs': meal[5],
                'weight_grams': meal[6],
                'cooking_method': meal[7],
                'timestamp': meal[8]
            })
        
        summary = {
            'date': str(target_date),
            'total_calories': round(total_calories, 1),
            'total_protein': round(total_protein, 1),
            'total_fat': round(total_fat, 1),
            'total_carbs': round(total_carbs, 1),
            'meal_count': len(meals),
            'meals': meals_list
        }
        
        if goal:
            summary['target_calories'] = goal[0]
            summary['target_protein'] = goal[1]
            summary['target_fat'] = goal[2]
            summary['target_carbs'] = goal[3]
            summary['remaining_calories'] = round(goal[0] - total_calories, 1)
            summary['calories_percentage'] = round((total_calories / goal[0]) * 100, 1) if goal[0] > 0 else 0
        
        return summary
    
    def set_daily_goal(self,
                      target_calories: float,
                      target_protein: Optional[float] = None,
                      target_fat: Optional[float] = None,
                      target_carbs: Optional[float] = None,
                      target_date: Optional[date] = None):
        """Set daily nutritional goals."""
        target_date = target_date or date.today()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO daily_goals (date, target_calories, target_protein, target_fat, target_carbs)
            VALUES (?, ?, ?, ?, ?)
        ''', (str(target_date), target_calories, target_protein, target_fat, target_carbs))
        
        conn.commit()
        conn.close()
    
    def get_weekly_summary(self, end_date: Optional[date] = None) -> Dict:
        """Get summary for the past 7 days."""
        end_date = end_date or date.today()
        start_date = end_date - timedelta(days=6)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT date, SUM(calories), SUM(protein), SUM(fat), SUM(carbs), COUNT(*)
            FROM meals
            WHERE date BETWEEN ? AND ?
            GROUP BY date
            ORDER BY date
        ''', (str(start_date), str(end_date)))
        
        daily_data = cursor.fetchall()
        conn.close()
        
        weekly_summary = {
            'start_date': str(start_date),
            'end_date': str(end_date),
            'daily_data': []
        }
        
        total_calories = 0
        total_protein = 0
        total_fat = 0
        total_carbs = 0
        
        for day in daily_data:
            daily_summary = {
                'date': day[0],
                'calories': round(day[1], 1),
                'protein': round(day[2], 1),
                'fat': round(day[3], 1),
                'carbs': round(day[4], 1),
                'meal_count': day[5]
            }
            weekly_summary['daily_data'].append(daily_summary)
            
            total_calories += day[1]
            total_protein += day[2]
            total_fat += day[3]
            total_carbs += day[4]
        
        days_count = len(daily_data) if daily_data else 1
        weekly_summary['average_daily_calories'] = round(total_calories / days_count, 1)
        weekly_summary['average_daily_protein'] = round(total_protein / days_count, 1)
        weekly_summary['average_daily_fat'] = round(total_fat / days_count, 1)
        weekly_summary['average_daily_carbs'] = round(total_carbs / days_count, 1)
        
        return weekly_summary
    
    def delete_meal(self, meal_id: int) -> bool:
        """Delete a meal by ID."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM meals WHERE id = ?', (meal_id,))
        deleted = cursor.rowcount > 0
        
        conn.commit()
        conn.close()
        
        return deleted
    
    def get_meals_by_type(self, meal_type: str, target_date: Optional[date] = None) -> List[Dict]:
        """Get all meals of a specific type for a day."""
        target_date = target_date or date.today()
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, food_name, calories, protein, fat, carbs, weight_grams, cooking_method, timestamp
            FROM meals
            WHERE date = ? AND meal_type = ?
            ORDER BY timestamp
        ''', (str(target_date), meal_type))
        
        meals = cursor.fetchall()
        conn.close()
        
        return [{
            'id': m[0],
            'food_name': m[1],
            'calories': m[2],
            'protein': m[3],
            'fat': m[4],
            'carbs': m[5],
            'weight_grams': m[6],
            'cooking_method': m[7],
            'timestamp': m[8]
        } for m in meals]

