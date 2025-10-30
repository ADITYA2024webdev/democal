"""
Meal Database for Diet Plan Generator
Contains comprehensive Indian and international meal options with nutritional data.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class MealType(Enum):
    BREAKFAST = "breakfast"
    LUNCH = "lunch"
    SNACK = "snack"
    DINNER = "dinner"


class DietaryType(Enum):
    VEGETARIAN = "vegetarian"
    NON_VEGETARIAN = "non_vegetarian"
    BOTH = "both"


@dataclass
class MealItem:
    name: str
    calories_per_serving: int
    protein: float
    carbs: float
    fat: float
    fiber: float
    sodium: int  # mg
    glycemic_index: str  # low, medium, high
    dietary_type: DietaryType
    meal_types: List[MealType]
    medical_friendly: List[str]  # diabetes, hypertension, thyroid
    description: str
    serving_size: str


class MealDatabase:
    """Database of meals with nutritional information."""
    
    def __init__(self):
        self.meals = self._initialize_meal_database()
    
    def _initialize_meal_database(self) -> List[MealItem]:
        """Initialize the comprehensive meal database."""
        return [
            # BREAKFAST OPTIONS
            MealItem(
                name="Oats Upma",
                calories_per_serving=180,
                protein=6.0,
                carbs=32.0,
                fat=4.0,
                fiber=4.0,
                sodium=400,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.BREAKFAST],
                medical_friendly=["diabetes", "hypertension"],
                description="Healthy oats cooked with vegetables and spices",
                serving_size="1 bowl (150g)"
            ),
            MealItem(
                name="Poha with Vegetables",
                calories_per_serving=200,
                protein=4.0,
                carbs=40.0,
                fat=3.0,
                fiber=2.0,
                sodium=350,
                glycemic_index="medium",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.BREAKFAST],
                medical_friendly=["thyroid"],
                description="Flattened rice with mixed vegetables and peanuts",
                serving_size="1 plate (200g)"
            ),
            MealItem(
                name="Egg White Scramble",
                calories_per_serving=120,
                protein=20.0,
                carbs=2.0,
                fat=2.0,
                fiber=0.0,
                sodium=200,
                glycemic_index="low",
                dietary_type=DietaryType.NON_VEGETARIAN,
                meal_types=[MealType.BREAKFAST],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Scrambled egg whites with herbs and vegetables",
                serving_size="3 egg whites"
            ),
            MealItem(
                name="Idli with Sambar",
                calories_per_serving=150,
                protein=6.0,
                carbs=28.0,
                fat=2.0,
                fiber=3.0,
                sodium=300,
                glycemic_index="medium",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.BREAKFAST],
                medical_friendly=["diabetes"],
                description="Steamed rice cakes with lentil curry",
                serving_size="2 idlis with sambar"
            ),
            
            # LUNCH OPTIONS
            MealItem(
                name="Brown Rice with Dal",
                calories_per_serving=280,
                protein=12.0,
                carbs=50.0,
                fat=4.0,
                fiber=6.0,
                sodium=400,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.LUNCH, MealType.DINNER],
                medical_friendly=["diabetes", "hypertension"],
                description="Brown rice with protein-rich lentil curry",
                serving_size="1 cup rice + 1 bowl dal"
            ),
            MealItem(
                name="Grilled Chicken Salad",
                calories_per_serving=250,
                protein=30.0,
                carbs=8.0,
                fat=10.0,
                fiber=4.0,
                sodium=300,
                glycemic_index="low",
                dietary_type=DietaryType.NON_VEGETARIAN,
                meal_types=[MealType.LUNCH, MealType.DINNER],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Grilled chicken breast with mixed vegetables",
                serving_size="150g chicken + salad"
            ),
            MealItem(
                name="Quinoa Vegetable Bowl",
                calories_per_serving=220,
                protein=8.0,
                carbs=35.0,
                fat=6.0,
                fiber=5.0,
                sodium=250,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.LUNCH, MealType.DINNER],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Quinoa with roasted vegetables and herbs",
                serving_size="1 bowl (200g)"
            ),
            MealItem(
                name="Fish Curry with Brown Rice",
                calories_per_serving=320,
                protein=25.0,
                carbs=35.0,
                fat=8.0,
                fiber=4.0,
                sodium=500,
                glycemic_index="medium",
                dietary_type=DietaryType.NON_VEGETARIAN,
                meal_types=[MealType.LUNCH, MealType.DINNER],
                medical_friendly=["diabetes", "thyroid"],
                description="Fish curry with coconut milk and brown rice",
                serving_size="150g fish + 1 cup rice"
            ),
            
            # SNACK OPTIONS
            MealItem(
                name="Mixed Nuts",
                calories_per_serving=160,
                protein=6.0,
                carbs=6.0,
                fat=14.0,
                fiber=3.0,
                sodium=5,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.SNACK],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Almonds, walnuts, and cashews mix",
                serving_size="30g (small handful)"
            ),
            MealItem(
                name="Greek Yogurt with Berries",
                calories_per_serving=120,
                protein=15.0,
                carbs=12.0,
                fat=2.0,
                fiber=2.0,
                sodium=50,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.SNACK],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Plain Greek yogurt with fresh berries",
                serving_size="150g yogurt + berries"
            ),
            MealItem(
                name="Roasted Chana",
                calories_per_serving=140,
                protein=8.0,
                carbs=20.0,
                fat=3.0,
                fiber=6.0,
                sodium=200,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.SNACK],
                medical_friendly=["diabetes", "hypertension"],
                description="Roasted chickpeas with spices",
                serving_size="40g"
            ),
            
            # DINNER OPTIONS
            MealItem(
                name="Vegetable Khichdi",
                calories_per_serving=200,
                protein=8.0,
                carbs=35.0,
                fat=3.0,
                fiber=4.0,
                sodium=300,
                glycemic_index="medium",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.DINNER],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Rice and lentil porridge with vegetables",
                serving_size="1 bowl (200g)"
            ),
            MealItem(
                name="Grilled Fish with Vegetables",
                calories_per_serving=240,
                protein=28.0,
                carbs=8.0,
                fat=10.0,
                fiber=3.0,
                sodium=250,
                glycemic_index="low",
                dietary_type=DietaryType.NON_VEGETARIAN,
                meal_types=[MealType.DINNER],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Grilled fish fillet with steamed vegetables",
                serving_size="150g fish + vegetables"
            ),
            MealItem(
                name="Paneer Tikka with Salad",
                calories_per_serving=220,
                protein=18.0,
                carbs=8.0,
                fat=12.0,
                fiber=3.0,
                sodium=400,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.DINNER],
                medical_friendly=["diabetes", "thyroid"],
                description="Grilled cottage cheese with fresh salad",
                serving_size="100g paneer + salad"
            ),
            
            # ADDITIONAL HEALTHY OPTIONS
            MealItem(
                name="Moong Dal Cheela",
                calories_per_serving=180,
                protein=12.0,
                carbs=25.0,
                fat=4.0,
                fiber=5.0,
                sodium=250,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.BREAKFAST, MealType.SNACK],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Lentil pancake with vegetables",
                serving_size="2 cheelas"
            ),
            MealItem(
                name="Chicken Soup",
                calories_per_serving=150,
                protein=20.0,
                carbs=8.0,
                fat=4.0,
                fiber=2.0,
                sodium=600,
                glycemic_index="low",
                dietary_type=DietaryType.NON_VEGETARIAN,
                meal_types=[MealType.SNACK, MealType.DINNER],
                medical_friendly=["diabetes", "thyroid"],
                description="Clear chicken soup with vegetables",
                serving_size="1 bowl (250ml)"
            ),
            MealItem(
                name="Sprouts Salad",
                calories_per_serving=100,
                protein=6.0,
                carbs=15.0,
                fat=2.0,
                fiber=4.0,
                sodium=150,
                glycemic_index="low",
                dietary_type=DietaryType.VEGETARIAN,
                meal_types=[MealType.SNACK, MealType.LUNCH],
                medical_friendly=["diabetes", "hypertension", "thyroid"],
                description="Mixed sprouts with vegetables and lemon",
                serving_size="1 bowl (150g)"
            )
        ]
    
    def get_meals_by_type(self, meal_type: MealType) -> List[MealItem]:
        """Get all meals for a specific meal type."""
        return [meal for meal in self.meals if meal_type in meal.meal_types]
    
    def get_meals_by_dietary_preference(self, dietary_type: DietaryType) -> List[MealItem]:
        """Get meals based on dietary preference."""
        return [meal for meal in self.meals 
                if meal.dietary_type == dietary_type or meal.dietary_type == DietaryType.BOTH]
    
    def get_medical_friendly_meals(self, medical_conditions: List[str]) -> List[MealItem]:
        """Get meals suitable for specific medical conditions."""
        if not medical_conditions or "none" in medical_conditions:
            return self.meals
        
        friendly_meals = []
        for meal in self.meals:
            if any(condition in meal.medical_friendly for condition in medical_conditions):
                friendly_meals.append(meal)
        
        return friendly_meals
    
    def filter_meals(self, meal_type: MealType, dietary_type: DietaryType, 
                    medical_conditions: List[str]) -> List[MealItem]:
        """Filter meals based on multiple criteria."""
        filtered_meals = []
        
        for meal in self.meals:
            # Check meal type
            if meal_type not in meal.meal_types:
                continue
            
            # Check dietary preference
            if meal.dietary_type != dietary_type and meal.dietary_type != DietaryType.BOTH:
                continue
            
            # Check medical conditions
            if medical_conditions and "none" not in medical_conditions:
                if not any(condition in meal.medical_friendly for condition in medical_conditions):
                    continue
            
            filtered_meals.append(meal)
        
        return filtered_meals
    
    def get_meal_by_name(self, name: str) -> Optional[MealItem]:
        """Get a specific meal by name."""
        for meal in self.meals:
            if meal.name.lower() == name.lower():
                return meal
        return None


# Initialize global meal database
meal_db = MealDatabase()


if __name__ == "__main__":
    # Test the meal database
    db = MealDatabase()
    
    print("Breakfast options:")
    breakfast_meals = db.get_meals_by_type(MealType.BREAKFAST)
    for meal in breakfast_meals[:3]:
        print(f"- {meal.name}: {meal.calories_per_serving} cal")
    
    print("\nDiabetes-friendly meals:")
    diabetes_meals = db.get_medical_friendly_meals(["diabetes"])
    for meal in diabetes_meals[:3]:
        print(f"- {meal.name}: {meal.calories_per_serving} cal")
