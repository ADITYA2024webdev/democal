"""
Diet Plan Generator
Creates personalized meal plans based on user requirements and nutritional goals.
"""

import random
from typing import Dict, List, Tuple
from dataclasses import dataclass

from .calculator import calculate_complete_profile, DietCalculator, MedicalCondition
from .meal_database import MealDatabase, MealType, DietaryType, MealItem


@dataclass
class DailyMealPlan:
    breakfast: MealItem
    lunch: MealItem
    snack: MealItem
    dinner: MealItem
    total_calories: int
    total_protein: float
    total_carbs: float
    total_fat: float


@dataclass
class DietPlan:
    user_profile: Dict
    nutritional_requirements: Dict
    daily_meal_plan: DailyMealPlan
    hydration_tips: List[str]
    lifestyle_tips: List[str]
    medical_considerations: List[str]


class DietPlanGenerator:
    """Generates personalized diet plans based on user requirements."""
    
    def __init__(self):
        self.meal_db = MealDatabase()
        self.calculator = DietCalculator()
    
    def generate_diet_plan(self, height_cm: float, weight_kg: float, age: int,
                          gender: str, dietary_preference: str, goal: str,
                          medical_conditions: List[str]) -> DietPlan:
        """
        Generate a complete personalized diet plan.
        
        Args:
            height_cm: Height in centimeters
            weight_kg: Weight in kilograms
            age: Age in years
            gender: Gender (male/female)
            dietary_preference: vegetarian/non_vegetarian
            goal: weight_loss/weight_gain/maintenance
            medical_conditions: List of medical conditions
            
        Returns:
            Complete diet plan with meals and recommendations
        """
        # Calculate nutritional profile
        profile = calculate_complete_profile(
            height_cm, weight_kg, age, gender, goal, medical_conditions
        )
        
        # Convert dietary preference
        dietary_type = DietaryType.VEGETARIAN if dietary_preference.lower() == "vegetarian" else DietaryType.NON_VEGETARIAN
        
        # Generate daily meal plan
        daily_plan = self._create_daily_meal_plan(
            target_calories=profile['daily_calories'],
            dietary_type=dietary_type,
            medical_conditions=medical_conditions
        )
        
        # Generate tips and recommendations
        hydration_tips = self._generate_hydration_tips(profile['water_requirement'])
        lifestyle_tips = self._generate_lifestyle_tips(goal, profile['bmi_category'])
        medical_tips = self._generate_medical_considerations(medical_conditions)
        
        return DietPlan(
            user_profile=profile['user_profile'],
            nutritional_requirements=profile,
            daily_meal_plan=daily_plan,
            hydration_tips=hydration_tips,
            lifestyle_tips=lifestyle_tips,
            medical_considerations=medical_tips
        )
    
    def _create_daily_meal_plan(self, target_calories: float, dietary_type: DietaryType,
                               medical_conditions: List[str]) -> DailyMealPlan:
        """Create a balanced daily meal plan."""
        
        # Calorie distribution (approximate)
        breakfast_calories = target_calories * 0.25  # 25%
        lunch_calories = target_calories * 0.35      # 35%
        snack_calories = target_calories * 0.15      # 15%
        dinner_calories = target_calories * 0.25     # 25%
        
        # Get filtered meals for each meal type
        breakfast_options = self.meal_db.filter_meals(
            MealType.BREAKFAST, dietary_type, medical_conditions
        )
        lunch_options = self.meal_db.filter_meals(
            MealType.LUNCH, dietary_type, medical_conditions
        )
        snack_options = self.meal_db.filter_meals(
            MealType.SNACK, dietary_type, medical_conditions
        )
        dinner_options = self.meal_db.filter_meals(
            MealType.DINNER, dietary_type, medical_conditions
        )
        
        # Select best meals based on calorie targets
        breakfast = self._select_best_meal(breakfast_options, breakfast_calories)
        lunch = self._select_best_meal(lunch_options, lunch_calories)
        snack = self._select_best_meal(snack_options, snack_calories)
        dinner = self._select_best_meal(dinner_options, dinner_calories)
        
        # Calculate totals
        total_calories = breakfast.calories_per_serving + lunch.calories_per_serving + \
                        snack.calories_per_serving + dinner.calories_per_serving
        total_protein = breakfast.protein + lunch.protein + snack.protein + dinner.protein
        total_carbs = breakfast.carbs + lunch.carbs + snack.carbs + dinner.carbs
        total_fat = breakfast.fat + lunch.fat + snack.fat + dinner.fat
        
        return DailyMealPlan(
            breakfast=breakfast,
            lunch=lunch,
            snack=snack,
            dinner=dinner,
            total_calories=total_calories,
            total_protein=round(total_protein, 1),
            total_carbs=round(total_carbs, 1),
            total_fat=round(total_fat, 1)
        )
    
    def _select_best_meal(self, meal_options: List[MealItem], target_calories: float) -> MealItem:
        """Select the best meal option based on calorie target."""
        if not meal_options:
            # Fallback meal if no options available
            return MealItem(
                name="Custom Meal",
                calories_per_serving=int(target_calories),
                protein=target_calories * 0.15 / 4,  # 15% protein
                carbs=target_calories * 0.55 / 4,    # 55% carbs
                fat=target_calories * 0.30 / 9,      # 30% fat
                fiber=5.0,
                sodium=300,
                glycemic_index="medium",
                dietary_type=DietaryType.BOTH,
                meal_types=[MealType.BREAKFAST],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Balanced custom meal",
                serving_size="1 serving"
            )
        
        # Find meal closest to target calories
        best_meal = min(meal_options, 
                       key=lambda meal: abs(meal.calories_per_serving - target_calories))
        
        return best_meal
    
    def _generate_hydration_tips(self, water_requirement: float) -> List[str]:
        """Generate personalized hydration tips."""
        tips = [
            f"💧 Drink at least {water_requirement}L of water daily",
            "🌅 Start your day with a glass of warm water",
            "🍽️ Drink water 30 minutes before meals",
            "🏃‍♂️ Increase water intake during physical activity",
            "🌿 Include herbal teas and coconut water for variety"
        ]
        
        if water_requirement > 3.0:
            tips.append("⏰ Set hourly reminders to drink water throughout the day")
        
        return tips
    
    def _generate_lifestyle_tips(self, goal: str, bmi_category: str) -> List[str]:
        """Generate lifestyle tips based on goal and BMI."""
        tips = []
        
        # Goal-specific tips
        if goal == "weight_loss":
            tips.extend([
                "🏃‍♂️ Include 30 minutes of cardio exercise daily",
                "🍽️ Practice portion control and mindful eating",
                "⏰ Maintain regular meal timings",
                "😴 Get 7-8 hours of quality sleep"
            ])
        elif goal == "weight_gain":
            tips.extend([
                "🏋️‍♂️ Focus on strength training exercises",
                "🍽️ Eat frequent, nutrient-dense meals",
                "🥜 Include healthy fats in your diet",
                "💪 Allow adequate rest between workouts"
            ])
        else:  # maintenance
            tips.extend([
                "⚖️ Monitor your weight weekly",
                "🏃‍♂️ Stay active with regular exercise",
                "🥗 Maintain a balanced diet",
                "📊 Track your nutrition intake"
            ])
        
        # BMI-specific tips
        if bmi_category == "Underweight":
            tips.append("🍯 Include calorie-dense healthy foods")
        elif bmi_category in ["Overweight", "Obese"]:
            tips.append("🚶‍♂️ Increase daily physical activity")
        
        # General tips
        tips.extend([
            "🧘‍♂️ Practice stress management techniques",
            "📱 Use a food diary to track your intake",
            "👥 Seek support from family and friends"
        ])
        
        return tips
    
    def _generate_medical_considerations(self, medical_conditions: List[str]) -> List[str]:
        """Generate medical considerations based on conditions."""
        considerations = []
        
        if "diabetes" in medical_conditions:
            considerations.extend([
                "🩺 Monitor blood glucose levels regularly",
                "🍎 Choose low glycemic index foods",
                "⏰ Maintain consistent meal timing",
                "💊 Take medications as prescribed by your doctor"
            ])
        
        if "hypertension" in medical_conditions:
            considerations.extend([
                "🧂 Limit sodium intake to less than 2300mg daily",
                "🍌 Include potassium-rich foods",
                "📊 Monitor blood pressure regularly",
                "🚭 Avoid smoking and limit alcohol"
            ])
        
        if "thyroid" in medical_conditions:
            considerations.extend([
                "💊 Take thyroid medication on empty stomach",
                "🐟 Ensure adequate iodine intake",
                "🥬 Limit goitrogenic foods if hypothyroid",
                "🩺 Regular thyroid function tests"
            ])
        
        if not considerations:
            considerations.extend([
                "🩺 Regular health check-ups are recommended",
                "💪 Maintain an active lifestyle",
                "🥗 Focus on whole, unprocessed foods"
            ])
        
        return considerations


def generate_personalized_diet_plan(height_cm: float, weight_kg: float, age: int,
                                   gender: str, dietary_preference: str, goal: str,
                                   medical_conditions: List[str]) -> Dict:
    """
    Main function to generate a complete personalized diet plan.
    
    Returns a dictionary with all diet plan information.
    """
    generator = DietPlanGenerator()
    diet_plan = generator.generate_diet_plan(
        height_cm, weight_kg, age, gender, dietary_preference, goal, medical_conditions
    )
    
    # Convert to dictionary for easy JSON serialization
    return {
        'user_profile': diet_plan.user_profile,
        'nutritional_requirements': diet_plan.nutritional_requirements,
        'daily_meal_plan': {
            'breakfast': {
                'name': diet_plan.daily_meal_plan.breakfast.name,
                'calories': diet_plan.daily_meal_plan.breakfast.calories_per_serving,
                'protein': diet_plan.daily_meal_plan.breakfast.protein,
                'carbs': diet_plan.daily_meal_plan.breakfast.carbs,
                'fat': diet_plan.daily_meal_plan.breakfast.fat,
                'description': diet_plan.daily_meal_plan.breakfast.description,
                'serving_size': diet_plan.daily_meal_plan.breakfast.serving_size
            },
            'lunch': {
                'name': diet_plan.daily_meal_plan.lunch.name,
                'calories': diet_plan.daily_meal_plan.lunch.calories_per_serving,
                'protein': diet_plan.daily_meal_plan.lunch.protein,
                'carbs': diet_plan.daily_meal_plan.lunch.carbs,
                'fat': diet_plan.daily_meal_plan.lunch.fat,
                'description': diet_plan.daily_meal_plan.lunch.description,
                'serving_size': diet_plan.daily_meal_plan.lunch.serving_size
            },
            'snack': {
                'name': diet_plan.daily_meal_plan.snack.name,
                'calories': diet_plan.daily_meal_plan.snack.calories_per_serving,
                'protein': diet_plan.daily_meal_plan.snack.protein,
                'carbs': diet_plan.daily_meal_plan.snack.carbs,
                'fat': diet_plan.daily_meal_plan.snack.fat,
                'description': diet_plan.daily_meal_plan.snack.description,
                'serving_size': diet_plan.daily_meal_plan.snack.serving_size
            },
            'dinner': {
                'name': diet_plan.daily_meal_plan.dinner.name,
                'calories': diet_plan.daily_meal_plan.dinner.calories_per_serving,
                'protein': diet_plan.daily_meal_plan.dinner.protein,
                'carbs': diet_plan.daily_meal_plan.dinner.carbs,
                'fat': diet_plan.daily_meal_plan.dinner.fat,
                'description': diet_plan.daily_meal_plan.dinner.description,
                'serving_size': diet_plan.daily_meal_plan.dinner.serving_size
            },
            'totals': {
                'calories': diet_plan.daily_meal_plan.total_calories,
                'protein': diet_plan.daily_meal_plan.total_protein,
                'carbs': diet_plan.daily_meal_plan.total_carbs,
                'fat': diet_plan.daily_meal_plan.total_fat
            }
        },
        'hydration_tips': diet_plan.hydration_tips,
        'lifestyle_tips': diet_plan.lifestyle_tips,
        'medical_considerations': diet_plan.medical_considerations
    }


if __name__ == "__main__":
    # Test the diet plan generator
    plan = generate_personalized_diet_plan(
        height_cm=170,
        weight_kg=70,
        age=25,
        gender="male",
        dietary_preference="vegetarian",
        goal="maintenance",
        medical_conditions=["none"]
    )
    
    print("Diet Plan Test:")
    print(f"Daily Calories: {plan['nutritional_requirements']['daily_calories']}")
    print(f"Breakfast: {plan['daily_meal_plan']['breakfast']['name']}")
    print(f"Lunch: {plan['daily_meal_plan']['lunch']['name']}")
    print(f"Snack: {plan['daily_meal_plan']['snack']['name']}")
    print(f"Dinner: {plan['daily_meal_plan']['dinner']['name']}")
