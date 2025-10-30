"""
Diet Plan Calculator Module
Handles BMI, BMR, and calorie calculations for personalized diet plans.
"""

import math
from typing import Dict, List, Tuple
from enum import Enum


class Gender(Enum):
    MALE = "male"
    FEMALE = "female"


class Goal(Enum):
    WEIGHT_LOSS = "weight_loss"
    WEIGHT_GAIN = "weight_gain"
    MAINTENANCE = "maintenance"


class DietaryPreference(Enum):
    VEGETARIAN = "vegetarian"
    NON_VEGETARIAN = "non_vegetarian"


class MedicalCondition(Enum):
    DIABETES = "diabetes"
    THYROID = "thyroid"
    HYPERTENSION = "hypertension"
    NONE = "none"


class DietCalculator:
    """Core calculator for diet plan metrics."""
    
    def __init__(self):
        self.activity_factor = 1.2  # Sedentary lifestyle default
        
    def calculate_bmi(self, weight_kg: float, height_cm: float) -> float:
        """
        Calculate Body Mass Index (BMI).
        
        Args:
            weight_kg: Weight in kilograms
            height_cm: Height in centimeters
            
        Returns:
            BMI value
        """
        height_m = height_cm / 100
        bmi = weight_kg / (height_m ** 2)
        return round(bmi, 1)
    
    def get_bmi_category(self, bmi: float) -> str:
        """Get BMI category based on WHO standards."""
        if bmi < 18.5:
            return "Underweight"
        elif 18.5 <= bmi < 25:
            return "Normal weight"
        elif 25 <= bmi < 30:
            return "Overweight"
        else:
            return "Obese"
    
    def calculate_bmr(self, weight_kg: float, height_cm: float, 
                     age: int, gender: Gender) -> float:
        """
        Calculate Basal Metabolic Rate using Mifflin-St Jeor formula.
        
        Args:
            weight_kg: Weight in kilograms
            height_cm: Height in centimeters
            age: Age in years
            gender: Gender (male/female)
            
        Returns:
            BMR in calories per day
        """
        if gender == Gender.MALE:
            bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
        else:  # Female
            bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161
            
        return round(bmr, 0)
    
    def calculate_daily_calories(self, bmr: float, goal: Goal) -> float:
        """
        Calculate daily calorie requirement based on BMR and goal.
        
        Args:
            bmr: Basal Metabolic Rate
            goal: Weight goal (loss, gain, maintenance)
            
        Returns:
            Daily calorie requirement
        """
        # Base calories with activity factor
        base_calories = bmr * self.activity_factor
        
        # Adjust based on goal
        if goal == Goal.WEIGHT_LOSS:
            # Create 500 calorie deficit for ~1 lb/week loss
            daily_calories = base_calories - 500
        elif goal == Goal.WEIGHT_GAIN:
            # Create 500 calorie surplus for ~1 lb/week gain
            daily_calories = base_calories + 500
        else:  # Maintenance
            daily_calories = base_calories
            
        # Ensure minimum safe calorie intake
        min_calories = 1200 if goal != Goal.WEIGHT_GAIN else 1500
        daily_calories = max(daily_calories, min_calories)
        
        return round(daily_calories, 0)
    
    def calculate_macronutrients(self, daily_calories: float, 
                                medical_conditions: List[MedicalCondition]) -> Dict[str, float]:
        """
        Calculate macronutrient distribution based on calories and medical conditions.
        
        Args:
            daily_calories: Daily calorie requirement
            medical_conditions: List of medical conditions
            
        Returns:
            Dictionary with protein, carbs, fat in grams
        """
        # Default macronutrient ratios
        protein_ratio = 0.25  # 25% protein
        carb_ratio = 0.45     # 45% carbs
        fat_ratio = 0.30      # 30% fat
        
        # Adjust for medical conditions
        if MedicalCondition.DIABETES in medical_conditions:
            # Lower carbs, higher protein for diabetes
            protein_ratio = 0.30
            carb_ratio = 0.35
            fat_ratio = 0.35
            
        if MedicalCondition.THYROID in medical_conditions:
            # Balanced approach for thyroid
            protein_ratio = 0.28
            carb_ratio = 0.42
            fat_ratio = 0.30
        
        # Calculate grams (protein: 4 cal/g, carbs: 4 cal/g, fat: 9 cal/g)
        protein_grams = (daily_calories * protein_ratio) / 4
        carb_grams = (daily_calories * carb_ratio) / 4
        fat_grams = (daily_calories * fat_ratio) / 9
        
        return {
            'protein': round(protein_grams, 1),
            'carbohydrates': round(carb_grams, 1),
            'fat': round(fat_grams, 1)
        }
    
    def get_water_requirement(self, weight_kg: float) -> float:
        """
        Calculate daily water requirement.
        
        Args:
            weight_kg: Weight in kilograms
            
        Returns:
            Water requirement in liters
        """
        # Basic formula: 35ml per kg body weight
        water_ml = weight_kg * 35
        water_liters = water_ml / 1000
        return round(water_liters, 1)
    
    def generate_health_insights(self, bmi: float, goal: Goal, 
                                medical_conditions: List[MedicalCondition]) -> List[str]:
        """
        Generate personalized health insights and tips.
        
        Args:
            bmi: Body Mass Index
            goal: Weight goal
            medical_conditions: List of medical conditions
            
        Returns:
            List of health insights
        """
        insights = []
        
        # BMI-based insights
        bmi_category = self.get_bmi_category(bmi)
        if bmi_category == "Underweight":
            insights.append("🔸 Focus on nutrient-dense foods to gain healthy weight")
            insights.append("🔸 Include healthy fats like nuts, avocados, and olive oil")
        elif bmi_category == "Overweight" or bmi_category == "Obese":
            insights.append("🔸 Prioritize portion control and regular physical activity")
            insights.append("🔸 Choose whole grains over refined carbohydrates")
        else:
            insights.append("🔸 Maintain your healthy weight with balanced nutrition")
        
        # Goal-based insights
        if goal == Goal.WEIGHT_LOSS:
            insights.append("🔸 Create a sustainable calorie deficit through diet and exercise")
            insights.append("🔸 Eat protein with every meal to maintain muscle mass")
        elif goal == Goal.WEIGHT_GAIN:
            insights.append("🔸 Eat frequent, nutrient-dense meals throughout the day")
            insights.append("🔸 Include strength training to build lean muscle mass")
        
        # Medical condition insights
        if MedicalCondition.DIABETES in medical_conditions:
            insights.append("🔸 Monitor blood sugar levels and choose low glycemic foods")
            insights.append("🔸 Pair carbohydrates with protein or healthy fats")
            
        if MedicalCondition.HYPERTENSION in medical_conditions:
            insights.append("🔸 Limit sodium intake to less than 2300mg per day")
            insights.append("🔸 Include potassium-rich foods like bananas and leafy greens")
            
        if MedicalCondition.THYROID in medical_conditions:
            insights.append("🔸 Ensure adequate iodine and selenium in your diet")
            insights.append("🔸 Avoid excessive consumption of goitrogenic foods")
        
        # General insights
        insights.append("🔸 Eat mindfully and chew your food thoroughly")
        insights.append("🔸 Stay consistent with meal timing for better metabolism")
        
        return insights


def calculate_complete_profile(height_cm: float, weight_kg: float, age: int,
                              gender: str, goal: str, 
                              medical_conditions: List[str]) -> Dict:
    """
    Calculate complete nutritional profile for a user.
    
    Args:
        height_cm: Height in centimeters
        weight_kg: Weight in kilograms
        age: Age in years
        gender: Gender string
        goal: Goal string
        medical_conditions: List of medical condition strings
        
    Returns:
        Complete nutritional profile dictionary
    """
    calculator = DietCalculator()
    
    # Convert string inputs to enums
    gender_enum = Gender.MALE if gender.lower() == "male" else Gender.FEMALE
    goal_enum = Goal(goal.lower())
    condition_enums = [MedicalCondition(condition.lower()) for condition in medical_conditions]
    
    # Calculate metrics
    bmi = calculator.calculate_bmi(weight_kg, height_cm)
    bmr = calculator.calculate_bmr(weight_kg, height_cm, age, gender_enum)
    daily_calories = calculator.calculate_daily_calories(bmr, goal_enum)
    macros = calculator.calculate_macronutrients(daily_calories, condition_enums)
    water_requirement = calculator.get_water_requirement(weight_kg)
    insights = calculator.generate_health_insights(bmi, goal_enum, condition_enums)
    
    return {
        'bmi': bmi,
        'bmi_category': calculator.get_bmi_category(bmi),
        'bmr': bmr,
        'daily_calories': daily_calories,
        'macronutrients': macros,
        'water_requirement': water_requirement,
        'health_insights': insights,
        'user_profile': {
            'height_cm': height_cm,
            'weight_kg': weight_kg,
            'age': age,
            'gender': gender,
            'goal': goal,
            'medical_conditions': medical_conditions
        }
    }


if __name__ == "__main__":
    # Test the calculator
    profile = calculate_complete_profile(
        height_cm=170,
        weight_kg=70,
        age=25,
        gender="male",
        goal="maintenance",
        medical_conditions=["none"]
    )
    
    print("Diet Calculator Test:")
    print(f"BMI: {profile['bmi']} ({profile['bmi_category']})")
    print(f"BMR: {profile['bmr']} calories")
    print(f"Daily Calories: {profile['daily_calories']} calories")
    print(f"Protein: {profile['macronutrients']['protein']}g")
    print(f"Water: {profile['water_requirement']}L")
