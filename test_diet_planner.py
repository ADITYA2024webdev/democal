#!/usr/bin/env python3
"""
Test Suite for Diet Plan Generator
Validates all functionality with various user profiles.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from diet_planner.diet_planner import generate_personalized_diet_plan
from diet_planner.calculator import DietCalculator, Gender


def test_bmi_calculation():
    """Test BMI calculation accuracy."""
    print("🧮 Testing BMI Calculations...")
    
    calculator = DietCalculator()
    
    # Test case 1: Normal BMI
    bmi1 = calculator.calculate_bmi(70, 170)  # Should be ~24.2
    assert 24.0 <= bmi1 <= 24.5, f"BMI calculation error: {bmi1}"
    
    # Test case 2: Underweight
    bmi2 = calculator.calculate_bmi(50, 170)  # Should be ~17.3
    assert 17.0 <= bmi2 <= 18.0, f"BMI calculation error: {bmi2}"
    
    # Test case 3: Overweight
    bmi3 = calculator.calculate_bmi(85, 170)  # Should be ~29.4
    assert 29.0 <= bmi3 <= 30.0, f"BMI calculation error: {bmi3}"
    
    print("✅ BMI calculations are accurate")


def test_bmr_calculation():
    """Test BMR calculation using Mifflin-St Jeor formula."""
    print("🔥 Testing BMR Calculations...")
    
    calculator = DietCalculator()
    
    # Test male BMR
    bmr_male = calculator.calculate_bmr(70, 170, 25, Gender.MALE)
    expected_male = (10 * 70) + (6.25 * 170) - (5 * 25) + 5  # 1662.5
    assert abs(bmr_male - expected_male) < 1, f"Male BMR error: {bmr_male} vs {expected_male}"

    # Test female BMR
    bmr_female = calculator.calculate_bmr(60, 165, 30, Gender.FEMALE)
    expected_female = (10 * 60) + (6.25 * 165) - (5 * 30) - 161  # 1470.25
    assert abs(bmr_female - expected_female) < 1, f"Female BMR error: {bmr_female} vs {expected_female}"
    
    print("✅ BMR calculations are accurate")


def test_diet_plan_generation():
    """Test complete diet plan generation for various profiles."""
    print("🍽️ Testing Diet Plan Generation...")
    
    test_cases = [
        {
            "name": "Young Male - Weight Loss",
            "params": {
                "height_cm": 175,
                "weight_kg": 80,
                "age": 25,
                "gender": "male",
                "dietary_preference": "non_vegetarian",
                "goal": "weight_loss",
                "medical_conditions": ["none"]
            }
        },
        {
            "name": "Middle-aged Female - Diabetic",
            "params": {
                "height_cm": 160,
                "weight_kg": 65,
                "age": 45,
                "gender": "female",
                "dietary_preference": "vegetarian",
                "goal": "maintenance",
                "medical_conditions": ["diabetes"]
            }
        },
        {
            "name": "Senior Male - Hypertension",
            "params": {
                "height_cm": 170,
                "weight_kg": 75,
                "age": 60,
                "gender": "male",
                "dietary_preference": "non_vegetarian",
                "goal": "weight_loss",
                "medical_conditions": ["hypertension"]
            }
        },
        {
            "name": "Young Female - Weight Gain",
            "params": {
                "height_cm": 165,
                "weight_kg": 50,
                "age": 22,
                "gender": "female",
                "dietary_preference": "vegetarian",
                "goal": "weight_gain",
                "medical_conditions": ["thyroid"]
            }
        }
    ]
    
    for test_case in test_cases:
        print(f"  Testing: {test_case['name']}")
        
        try:
            plan = generate_personalized_diet_plan(**test_case['params'])
            
            # Validate required fields
            assert 'nutritional_requirements' in plan
            assert 'daily_meal_plan' in plan
            assert 'hydration_tips' in plan
            assert 'lifestyle_tips' in plan
            assert 'medical_considerations' in plan
            
            # Validate nutritional data
            nutrition = plan['nutritional_requirements']
            assert nutrition['bmi'] > 0
            assert nutrition['bmr'] > 0
            assert nutrition['daily_calories'] > 0
            assert nutrition['water_requirement'] > 0
            
            # Validate meal plan
            meals = plan['daily_meal_plan']
            assert 'breakfast' in meals
            assert 'lunch' in meals
            assert 'snack' in meals
            assert 'dinner' in meals
            assert 'totals' in meals
            
            # Validate meal structure
            for meal_type in ['breakfast', 'lunch', 'snack', 'dinner']:
                meal = meals[meal_type]
                assert 'name' in meal
                assert 'calories' in meal
                assert 'protein' in meal
                assert 'carbs' in meal
                assert 'fat' in meal
                assert meal['calories'] > 0
            
            # Validate totals
            totals = meals['totals']
            assert totals['calories'] > 0
            assert totals['protein'] > 0
            assert totals['carbs'] > 0
            assert totals['fat'] > 0
            
            # Validate tips
            assert len(plan['hydration_tips']) > 0
            assert len(plan['lifestyle_tips']) > 0
            assert len(plan['medical_considerations']) > 0
            
            print(f"    ✅ {test_case['name']} - Plan generated successfully")
            print(f"       BMI: {nutrition['bmi']} | Calories: {nutrition['daily_calories']}")
            
        except Exception as e:
            print(f"    ❌ {test_case['name']} - Error: {str(e)}")
            raise
    
    print("✅ All diet plan generation tests passed")


def test_medical_conditions():
    """Test diet plans for different medical conditions."""
    print("🏥 Testing Medical Condition Handling...")
    
    conditions_to_test = ["diabetes", "hypertension", "thyroid"]
    
    for condition in conditions_to_test:
        print(f"  Testing condition: {condition}")
        
        plan = generate_personalized_diet_plan(
            height_cm=170,
            weight_kg=70,
            age=35,
            gender="female",
            dietary_preference="vegetarian",
            goal="maintenance",
            medical_conditions=[condition]
        )
        
        # Check that medical considerations include the condition
        medical_tips = plan['medical_considerations']
        condition_mentioned = any(condition.lower() in tip.lower() for tip in medical_tips)
        
        if condition == "diabetes":
            assert any("blood" in tip.lower() or "glucose" in tip.lower() for tip in medical_tips)
        elif condition == "hypertension":
            assert any("sodium" in tip.lower() or "blood pressure" in tip.lower() for tip in medical_tips)
        elif condition == "thyroid":
            assert any("thyroid" in tip.lower() or "iodine" in tip.lower() for tip in medical_tips)
        
        print(f"    ✅ {condition} - Medical considerations included")
    
    print("✅ Medical condition handling tests passed")


def test_dietary_preferences():
    """Test vegetarian vs non-vegetarian meal suggestions."""
    print("🥗 Testing Dietary Preferences...")
    
    # Test vegetarian plan
    veg_plan = generate_personalized_diet_plan(
        height_cm=170,
        weight_kg=70,
        age=25,
        gender="male",
        dietary_preference="vegetarian",
        goal="maintenance",
        medical_conditions=["none"]
    )
    
    # Test non-vegetarian plan
    non_veg_plan = generate_personalized_diet_plan(
        height_cm=170,
        weight_kg=70,
        age=25,
        gender="male",
        dietary_preference="non_vegetarian",
        goal="maintenance",
        medical_conditions=["none"]
    )
    
    # Both should generate valid plans
    assert veg_plan['daily_meal_plan']['breakfast']['name']
    assert non_veg_plan['daily_meal_plan']['breakfast']['name']
    
    print("✅ Dietary preference tests passed")


def run_comprehensive_test():
    """Run all tests."""
    print("🧪 Starting Comprehensive Diet Plan Generator Tests")
    print("=" * 60)
    
    try:
        test_bmi_calculation()
        test_bmr_calculation()
        test_diet_plan_generation()
        test_medical_conditions()
        test_dietary_preferences()
        
        print("=" * 60)
        print("🎉 ALL TESTS PASSED! Diet Plan Generator is working perfectly!")
        print("=" * 60)
        
        # Generate a sample plan for demonstration
        print("\n📋 Sample Diet Plan Generation:")
        sample_plan = generate_personalized_diet_plan(
            height_cm=170,
            weight_kg=70,
            age=25,
            gender="male",
            dietary_preference="vegetarian",
            goal="maintenance",
            medical_conditions=["none"]
        )
        
        nutrition = sample_plan['nutritional_requirements']
        meals = sample_plan['daily_meal_plan']
        
        print(f"👤 Profile: 25-year-old male, 170cm, 70kg")
        print(f"📊 BMI: {nutrition['bmi']} ({nutrition['bmi_category']})")
        print(f"🔥 BMR: {nutrition['bmr']} calories")
        print(f"🍽️ Daily Calories: {nutrition['daily_calories']} calories")
        print(f"💧 Water: {nutrition['water_requirement']}L")
        print(f"🌅 Breakfast: {meals['breakfast']['name']} ({meals['breakfast']['calories']} cal)")
        print(f"🌞 Lunch: {meals['lunch']['name']} ({meals['lunch']['calories']} cal)")
        print(f"🍎 Snack: {meals['snack']['name']} ({meals['snack']['calories']} cal)")
        print(f"🌙 Dinner: {meals['dinner']['name']} ({meals['dinner']['calories']} cal)")
        print(f"📈 Total: {meals['totals']['calories']} calories")
        
        return True
        
    except Exception as e:
        print(f"❌ TEST FAILED: {str(e)}")
        return False


if __name__ == "__main__":
    success = run_comprehensive_test()
    sys.exit(0 if success else 1)
