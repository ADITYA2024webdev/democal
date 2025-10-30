"""
Diet Planner Module
Personalized diet plan generation for DemoCal.
"""

from .calculator import DietCalculator, calculate_complete_profile
from .meal_database import MealDatabase, MealItem, MealType, DietaryType
from .diet_planner import DietPlanGenerator, generate_personalized_diet_plan

__version__ = "1.0.0"
__author__ = "DemoCal Team"

__all__ = [
    "DietCalculator",
    "calculate_complete_profile", 
    "MealDatabase",
    "MealItem",
    "MealType",
    "DietaryType",
    "DietPlanGenerator",
    "generate_personalized_diet_plan"
]
