"""
Personalized calorie planner with BMR and TDEE calculations.
Uses Mifflin-St Jeor formula for accurate calorie recommendations.
"""

from typing import Dict, Tuple, List
from enum import Enum
import sqlite3
from pathlib import Path
from datetime import datetime


class Gender(Enum):
    """Gender options for BMR calculation."""
    MALE = "male"
    FEMALE = "female"


class ActivityLevel(Enum):
    """Activity level multipliers for TDEE calculation."""
    SEDENTARY = ("sedentary", 1.2, "Little or no exercise")
    LIGHTLY_ACTIVE = ("lightly_active", 1.375, "Light exercise 1-3 days/week")
    MODERATELY_ACTIVE = ("moderately_active", 1.55, "Moderate exercise 3-5 days/week")
    VERY_ACTIVE = ("very_active", 1.725, "Hard exercise 6-7 days/week")
    EXTREMELY_ACTIVE = ("extremely_active", 1.9, "Very hard exercise & physical job")
    
    def __init__(self, key, multiplier, description):
        self.key = key
        self.multiplier = multiplier
        self.description = description


class Goal(Enum):
    """Weight goals with calorie adjustments."""
    LOSE_AGGRESSIVE = ("lose_aggressive", -1000, "Lose 1 kg/week (aggressive)")
    LOSE_MODERATE = ("lose_moderate", -500, "Lose 0.5 kg/week (moderate)")
    LOSE_SLOW = ("lose_slow", -250, "Lose 0.25 kg/week (slow)")
    MAINTAIN = ("maintain", 0, "Maintain current weight")
    GAIN_SLOW = ("gain_slow", 250, "Gain 0.25 kg/week (slow)")
    GAIN_MODERATE = ("gain_moderate", 500, "Gain 0.5 kg/week (moderate)")
    GAIN_AGGRESSIVE = ("gain_aggressive", 1000, "Gain 1 kg/week (aggressive)")
    
    def __init__(self, key, adjustment, description):
        self.key = key
        self.adjustment = adjustment
        self.description = description


class CaloriePlanner:
    """Calculate personalized calorie targets using Mifflin-St Jeor formula."""
    
    def __init__(self, db_path: str = "data/meal_log.db"):
        """
        Initialize calorie planner.
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def calculate_bmr(weight_kg: float, 
                     height_cm: float, 
                     age: int, 
                     gender: Gender) -> float:
        """
        Calculate Basal Metabolic Rate using Mifflin-St Jeor formula.
        
        Mifflin-St Jeor Formula:
        - Men: BMR = (10 × weight in kg) + (6.25 × height in cm) - (5 × age in years) + 5
        - Women: BMR = (10 × weight in kg) + (6.25 × height in cm) - (5 × age in years) - 161
        
        Args:
            weight_kg: Weight in kilograms
            height_cm: Height in centimeters
            age: Age in years
            gender: Gender (male/female)
            
        Returns:
            BMR in calories per day
        """
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age)
        
        if gender == Gender.MALE:
            bmr += 5
        else:  # Female
            bmr -= 161
        
        return round(bmr, 1)
    
    @staticmethod
    def calculate_tdee(bmr: float, activity_level: ActivityLevel) -> float:
        """
        Calculate Total Daily Energy Expenditure.
        
        TDEE = BMR × Activity Level Multiplier
        
        Args:
            bmr: Basal Metabolic Rate
            activity_level: Activity level
            
        Returns:
            TDEE in calories per day
        """
        return round(bmr * activity_level.multiplier, 1)
    
    @staticmethod
    def calculate_target_calories(tdee: float, goal: Goal) -> float:
        """
        Calculate target calories based on goal.
        
        Args:
            tdee: Total Daily Energy Expenditure
            goal: Weight goal
            
        Returns:
            Target calories per day
        """
        target = tdee + goal.adjustment
        
        # Safety limits
        if target < 1200:
            target = 1200  # Minimum safe calories for women
        elif target > 5000:
            target = 5000  # Maximum reasonable calories
        
        return round(target, 1)
    
    @staticmethod
    def calculate_macros(target_calories: float, 
                        macro_split: str = "balanced") -> Dict[str, float]:
        """
        Calculate macro targets based on calorie goal.
        
        Args:
            target_calories: Target daily calories
            macro_split: Macro distribution type
                - "balanced": 30% protein, 30% fat, 40% carbs
                - "high_protein": 40% protein, 30% fat, 30% carbs
                - "low_carb": 35% protein, 45% fat, 20% carbs
                - "high_carb": 20% protein, 20% fat, 60% carbs
                
        Returns:
            Dictionary with macro targets in grams
        """
        splits = {
            "balanced": {"protein": 0.30, "fat": 0.30, "carbs": 0.40},
            "high_protein": {"protein": 0.40, "fat": 0.30, "carbs": 0.30},
            "low_carb": {"protein": 0.35, "fat": 0.45, "carbs": 0.20},
            "high_carb": {"protein": 0.20, "fat": 0.20, "carbs": 0.60}
        }
        
        split = splits.get(macro_split, splits["balanced"])
        
        # Calories per gram: Protein = 4, Fat = 9, Carbs = 4
        protein_grams = (target_calories * split["protein"]) / 4
        fat_grams = (target_calories * split["fat"]) / 9
        carbs_grams = (target_calories * split["carbs"]) / 4
        
        return {
            "protein": round(protein_grams, 1),
            "fat": round(fat_grams, 1),
            "carbs": round(carbs_grams, 1)
        }
    
    def create_personalized_plan(self,
                                weight_kg: float,
                                height_cm: float,
                                age: int,
                                gender: str,
                                activity_level: str,
                                goal: str,
                                macro_split: str = "balanced") -> Dict:
        """
        Create a complete personalized nutrition plan.
        
        Args:
            weight_kg: Weight in kg
            height_cm: Height in cm
            age: Age in years
            gender: "male" or "female"
            activity_level: Activity level key
            goal: Goal key
            macro_split: Macro distribution type
            
        Returns:
            Complete nutrition plan
        """
        # Convert strings to enums
        gender_enum = Gender.MALE if gender.lower() == "male" else Gender.FEMALE
        
        activity_enum = None
        for level in ActivityLevel:
            if level.key == activity_level:
                activity_enum = level
                break
        if not activity_enum:
            activity_enum = ActivityLevel.MODERATELY_ACTIVE
        
        goal_enum = None
        for g in Goal:
            if g.key == goal:
                goal_enum = g
                break
        if not goal_enum:
            goal_enum = Goal.MAINTAIN
        
        # Calculate BMR
        bmr = self.calculate_bmr(weight_kg, height_cm, age, gender_enum)
        
        # Calculate TDEE
        tdee = self.calculate_tdee(bmr, activity_enum)
        
        # Calculate target calories
        target_calories = self.calculate_target_calories(tdee, goal_enum)
        
        # Calculate macros
        macros = self.calculate_macros(target_calories, macro_split)
        
        # Calculate estimated weight change per week
        calorie_deficit = tdee - target_calories
        estimated_weight_change_kg = -(calorie_deficit * 7) / 7700  # 7700 cal ≈ 1 kg
        
        plan = {
            "user_info": {
                "weight_kg": weight_kg,
                "height_cm": height_cm,
                "age": age,
                "gender": gender,
                "activity_level": activity_level,
                "goal": goal
            },
            "calculations": {
                "bmr": bmr,
                "tdee": tdee,
                "target_calories": target_calories,
                "calorie_adjustment": goal_enum.adjustment,
                "estimated_weight_change_per_week_kg": round(estimated_weight_change_kg, 2)
            },
            "macro_targets": macros,
            "recommendations": self._generate_recommendations(
                bmr, tdee, target_calories, goal_enum, macros
            )
        }
        
        return plan
    
    @staticmethod
    def _generate_recommendations(bmr: float, 
                                  tdee: float, 
                                  target_calories: float,
                                  goal: Goal,
                                  macros: Dict) -> List[str]:
        """Generate personalized recommendations."""
        recommendations = []
        
        # BMR recommendation
        recommendations.append(f"💡 Your BMR is {bmr:.0f} calories - this is what your body burns at rest")
        
        # TDEE recommendation
        recommendations.append(f"🔥 Your TDEE is {tdee:.0f} calories - this includes your daily activity")
        
        # Goal-specific recommendations
        if goal.adjustment < 0:
            recommendations.append(f"📉 To {goal.description.lower()}, aim for {target_calories:.0f} calories/day")
            recommendations.append("⚠️ Don't go below 1200 calories/day for safety")
            recommendations.append("🏋️ Combine with exercise for best results")
        elif goal.adjustment > 0:
            recommendations.append(f"📈 To {goal.description.lower()}, aim for {target_calories:.0f} calories/day")
            recommendations.append("💪 Focus on protein-rich foods and strength training")
        else:
            recommendations.append(f"⚖️ To maintain weight, aim for {target_calories:.0f} calories/day")
        
        # Macro recommendations
        recommendations.append(f"🥩 Protein target: {macros['protein']:.0f}g/day")
        recommendations.append(f"🥑 Fat target: {macros['fat']:.0f}g/day")
        recommendations.append(f"🍞 Carbs target: {macros['carbs']:.0f}g/day")
        
        # Hydration
        recommendations.append("💧 Drink at least 2-3 liters of water daily")
        
        return recommendations
    
    @staticmethod
    def get_bmi(weight_kg: float, height_cm: float) -> Tuple[float, str]:
        """
        Calculate BMI and category.
        
        Returns:
            Tuple of (BMI value, category)
        """
        height_m = height_cm / 100
        bmi = weight_kg / (height_m ** 2)
        
        if bmi < 18.5:
            category = "Underweight"
        elif bmi < 25:
            category = "Normal weight"
        elif bmi < 30:
            category = "Overweight"
        else:
            category = "Obese"
        
        return round(bmi, 1), category

