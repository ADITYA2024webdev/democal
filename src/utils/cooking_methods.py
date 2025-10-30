"""
Cooking method adjustments for calorie calculations.
Different cooking methods affect the final calorie content of food.
"""

from typing import Dict, Tuple
from enum import Enum


class CookingMethod(Enum):
    """Cooking methods with their calorie adjustment factors."""
    RAW = "raw"
    BOILED = "boiled"
    STEAMED = "steamed"
    GRILLED = "grilled"
    BAKED = "baked"
    ROASTED = "roasted"
    FRIED = "fried"
    DEEP_FRIED = "deep_fried"
    STIR_FRIED = "stir_fried"
    SAUTEED = "sauteed"
    MICROWAVED = "microwaved"
    AIR_FRIED = "air_fried"


class CookingMethodAdjuster:
    """Adjust nutritional values based on cooking method."""
    
    # Calorie multipliers for different cooking methods
    # Based on oil absorption, moisture loss, and added fats
    COOKING_MULTIPLIERS = {
        CookingMethod.RAW: {
            'calories': 1.0,
            'fat': 1.0,
            'description': 'No cooking, original nutritional values'
        },
        CookingMethod.BOILED: {
            'calories': 0.95,
            'fat': 1.0,
            'description': 'Slight nutrient loss in water, no added fat'
        },
        CookingMethod.STEAMED: {
            'calories': 0.98,
            'fat': 1.0,
            'description': 'Minimal nutrient loss, no added fat'
        },
        CookingMethod.GRILLED: {
            'calories': 1.05,
            'fat': 1.1,
            'description': 'Fat drips away but some charring adds calories'
        },
        CookingMethod.BAKED: {
            'calories': 1.0,
            'fat': 1.0,
            'description': 'Dry heat, minimal change in calories'
        },
        CookingMethod.ROASTED: {
            'calories': 1.05,
            'fat': 1.15,
            'description': 'Often uses oil, slight increase in calories'
        },
        CookingMethod.FRIED: {
            'calories': 1.5,
            'fat': 2.5,
            'description': 'Significant oil absorption, major calorie increase'
        },
        CookingMethod.DEEP_FRIED: {
            'calories': 1.7,
            'fat': 3.0,
            'description': 'Maximum oil absorption, highest calorie increase'
        },
        CookingMethod.STIR_FRIED: {
            'calories': 1.25,
            'fat': 1.8,
            'description': 'Moderate oil use, moderate calorie increase'
        },
        CookingMethod.SAUTEED: {
            'calories': 1.2,
            'fat': 1.6,
            'description': 'Light oil use, slight calorie increase'
        },
        CookingMethod.MICROWAVED: {
            'calories': 0.97,
            'fat': 1.0,
            'description': 'Quick cooking, minimal nutrient loss'
        },
        CookingMethod.AIR_FRIED: {
            'calories': 1.1,
            'fat': 1.2,
            'description': 'Minimal oil, healthier than deep frying'
        }
    }
    
    # Additional oil/fat added (in grams per 100g of food)
    OIL_ADDED = {
        CookingMethod.RAW: 0,
        CookingMethod.BOILED: 0,
        CookingMethod.STEAMED: 0,
        CookingMethod.GRILLED: 2,
        CookingMethod.BAKED: 3,
        CookingMethod.ROASTED: 5,
        CookingMethod.FRIED: 15,
        CookingMethod.DEEP_FRIED: 20,
        CookingMethod.STIR_FRIED: 8,
        CookingMethod.SAUTEED: 6,
        CookingMethod.MICROWAVED: 0,
        CookingMethod.AIR_FRIED: 3
    }
    
    @classmethod
    def adjust_nutrition(cls, 
                        base_calories: float,
                        base_protein: float,
                        base_fat: float,
                        base_carbs: float,
                        cooking_method: CookingMethod,
                        weight_grams: float = 100.0) -> Dict[str, float]:
        """
        Adjust nutritional values based on cooking method.
        
        Args:
            base_calories: Base calories (per 100g or portion)
            base_protein: Base protein in grams
            base_fat: Base fat in grams
            base_carbs: Base carbs in grams
            cooking_method: Cooking method used
            weight_grams: Weight of the portion in grams
            
        Returns:
            Dictionary with adjusted nutritional values
        """
        multipliers = cls.COOKING_MULTIPLIERS.get(cooking_method, cls.COOKING_MULTIPLIERS[CookingMethod.RAW])
        oil_added = cls.OIL_ADDED.get(cooking_method, 0)
        
        # Calculate oil calories (9 calories per gram of fat)
        oil_calories = (oil_added * weight_grams / 100.0) * 9
        
        # Adjust base values
        adjusted_calories = (base_calories * multipliers['calories']) + oil_calories
        adjusted_fat = (base_fat * multipliers['fat']) + (oil_added * weight_grams / 100.0)
        adjusted_protein = base_protein * 0.98  # Slight protein loss in most cooking methods
        adjusted_carbs = base_carbs  # Carbs generally stable
        
        return {
            'calories': round(adjusted_calories, 1),
            'protein': round(adjusted_protein, 1),
            'fat': round(adjusted_fat, 1),
            'carbs': round(adjusted_carbs, 1),
            'cooking_method': cooking_method.value,
            'description': multipliers['description'],
            'oil_added_grams': round(oil_added * weight_grams / 100.0, 1)
        }
    
    @classmethod
    def get_method_info(cls, cooking_method: CookingMethod) -> Dict[str, any]:
        """Get information about a cooking method."""
        multipliers = cls.COOKING_MULTIPLIERS.get(cooking_method, cls.COOKING_MULTIPLIERS[CookingMethod.RAW])
        oil_added = cls.OIL_ADDED.get(cooking_method, 0)
        
        return {
            'method': cooking_method.value,
            'calorie_multiplier': multipliers['calories'],
            'fat_multiplier': multipliers['fat'],
            'oil_added_per_100g': oil_added,
            'description': multipliers['description'],
            'health_rating': cls._get_health_rating(cooking_method)
        }
    
    @classmethod
    def _get_health_rating(cls, cooking_method: CookingMethod) -> Tuple[str, str]:
        """
        Get health rating for cooking method.
        
        Returns:
            Tuple of (rating, emoji)
        """
        healthy_methods = [CookingMethod.STEAMED, CookingMethod.BOILED, CookingMethod.RAW, CookingMethod.MICROWAVED]
        moderate_methods = [CookingMethod.GRILLED, CookingMethod.BAKED, CookingMethod.ROASTED, CookingMethod.AIR_FRIED]
        
        if cooking_method in healthy_methods:
            return ("Healthy", "🟢")
        elif cooking_method in moderate_methods:
            return ("Moderate", "🟡")
        else:
            return ("Less Healthy", "🔴")
    
    @classmethod
    def compare_methods(cls, 
                       base_calories: float,
                       base_fat: float,
                       weight_grams: float = 100.0) -> Dict[str, Dict]:
        """
        Compare nutritional impact of different cooking methods.
        
        Args:
            base_calories: Base calories
            base_fat: Base fat
            weight_grams: Weight in grams
            
        Returns:
            Dictionary comparing all cooking methods
        """
        comparison = {}
        
        for method in CookingMethod:
            multipliers = cls.COOKING_MULTIPLIERS[method]
            oil_added = cls.OIL_ADDED[method]
            oil_calories = (oil_added * weight_grams / 100.0) * 9
            
            adjusted_calories = (base_calories * multipliers['calories']) + oil_calories
            adjusted_fat = (base_fat * multipliers['fat']) + (oil_added * weight_grams / 100.0)
            
            health_rating, emoji = cls._get_health_rating(method)
            
            comparison[method.value] = {
                'calories': round(adjusted_calories, 1),
                'fat': round(adjusted_fat, 1),
                'calorie_increase': round(adjusted_calories - base_calories, 1),
                'fat_increase': round(adjusted_fat - base_fat, 1),
                'health_rating': health_rating,
                'emoji': emoji,
                'description': multipliers['description']
            }
        
        return comparison
    
    @classmethod
    def get_all_methods(cls) -> list:
        """Get list of all cooking methods."""
        return [method.value for method in CookingMethod]
    
    @classmethod
    def get_method_from_string(cls, method_str: str) -> CookingMethod:
        """Convert string to CookingMethod enum."""
        try:
            return CookingMethod(method_str.lower().replace(' ', '_'))
        except ValueError:
            return CookingMethod.RAW


# Example usage
if __name__ == "__main__":
    # Example: Chicken breast
    base_calories = 165  # per 100g
    base_protein = 31
    base_fat = 3.6
    base_carbs = 0
    
    print("Chicken Breast (100g) - Cooking Method Comparison:\n")
    
    for method in CookingMethod:
        result = CookingMethodAdjuster.adjust_nutrition(
            base_calories, base_protein, base_fat, base_carbs, method, 100
        )
        health_rating, emoji = CookingMethodAdjuster._get_health_rating(method)
        
        print(f"{emoji} {method.value.upper().replace('_', ' ')}")
        print(f"   Calories: {result['calories']} kcal")
        print(f"   Fat: {result['fat']}g")
        print(f"   {result['description']}")
        print()

