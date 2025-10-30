"""Reusable Streamlit components for DemoCal."""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, Optional, Tuple


def create_nutrition_chart(nutrition_data: Dict) -> Tuple[Optional[go.Figure], Optional[go.Figure]]:
    """
    Create nutrition visualization charts.
    
    Args:
        nutrition_data: Dictionary containing nutrition information
        
    Returns:
        Tuple of (pie_chart, bar_chart) or (None, None) if no data
    """
    if not nutrition_data:
        return None, None
    
    # Extract macronutrients
    protein = nutrition_data.get('protein', 0)
    fat = nutrition_data.get('fat', 0)
    carbs = nutrition_data.get('carbs', 0)
    
    # Calculate calories from macros
    protein_cal = protein * 4
    fat_cal = fat * 9
    carb_cal = carbs * 4
    
    # Color scheme
    colors = {
        'Protein': '#FF6B6B',
        'Fat': '#4ECDC4',
        'Carbs': '#45B7D1'
    }
    
    # Pie chart for calorie distribution
    fig_pie = px.pie(
        values=[protein_cal, fat_cal, carb_cal],
        names=['Protein', 'Fat', 'Carbs'],
        title="Macronutrient Distribution (Calories)",
        color_discrete_map=colors,
        hole=0.4
    )
    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
    fig_pie.update_layout(
        showlegend=True,
        height=400,
        font=dict(size=12)
    )
    
    # Bar chart for grams
    fig_bar = px.bar(
        x=['Protein', 'Fat', 'Carbs'],
        y=[protein, fat, carbs],
        title="Macronutrients (grams)",
        color=['Protein', 'Fat', 'Carbs'],
        color_discrete_map=colors
    )
    fig_bar.update_layout(
        showlegend=False,
        height=400,
        xaxis_title="Macronutrient",
        yaxis_title="Grams",
        font=dict(size=12)
    )
    fig_bar.update_traces(texttemplate='%{y:.1f}g', textposition='outside')
    
    return fig_pie, fig_bar


def create_calorie_gauge(calories: float, max_calories: float = 2000) -> go.Figure:
    """
    Create a gauge chart for calorie visualization.
    
    Args:
        calories: Current calorie value
        max_calories: Maximum calories for the gauge
        
    Returns:
        Plotly gauge figure
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=calories,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Calories"},
        delta={'reference': max_calories * 0.25},  # 25% of daily intake
        gauge={
            'axis': {'range': [None, max_calories]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, max_calories * 0.5], 'color': "lightgray"},
                {'range': [max_calories * 0.5, max_calories * 0.8], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': max_calories * 0.9
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig


def display_nutrition_metrics(nutrition_data: Dict, portion_weight: float = 100) -> None:
    """
    Display nutrition metrics in a formatted layout.
    
    Args:
        nutrition_data: Dictionary containing nutrition information
        portion_weight: Weight of the portion in grams
    """
    if not nutrition_data:
        st.warning("No nutrition data available")
        return
    
    # Main metrics
    col1, col2, col3, col4 = st.columns(4)
    
    calories = nutrition_data.get('calories', 0)
    protein = nutrition_data.get('protein', 0)
    fat = nutrition_data.get('fat', 0)
    carbs = nutrition_data.get('carbs', 0)
    
    with col1:
        st.metric(
            label="🔥 Calories",
            value=f"{calories:.0f}",
            help=f"Total calories for {portion_weight}g portion"
        )
    
    with col2:
        st.metric(
            label="🥩 Protein",
            value=f"{protein:.1f}g",
            help="Protein content (4 calories per gram)"
        )
    
    with col3:
        st.metric(
            label="🧈 Fat",
            value=f"{fat:.1f}g",
            help="Fat content (9 calories per gram)"
        )
    
    with col4:
        st.metric(
            label="🍞 Carbs",
            value=f"{carbs:.1f}g",
            help="Carbohydrate content (4 calories per gram)"
        )


def create_nutrition_comparison(foods_data: list) -> go.Figure:
    """
    Create a comparison chart for multiple foods.
    
    Args:
        foods_data: List of dictionaries containing food nutrition data
        
    Returns:
        Plotly comparison figure
    """
    if not foods_data:
        return None
    
    # Prepare data for comparison
    food_names = [food.get('name', f'Food {i+1}') for i, food in enumerate(foods_data)]
    calories = [food.get('calories', 0) for food in foods_data]
    protein = [food.get('protein', 0) for food in foods_data]
    fat = [food.get('fat', 0) for food in foods_data]
    carbs = [food.get('carbs', 0) for food in foods_data]
    
    # Create grouped bar chart
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Protein',
        x=food_names,
        y=protein,
        marker_color='#FF6B6B'
    ))
    
    fig.add_trace(go.Bar(
        name='Fat',
        x=food_names,
        y=fat,
        marker_color='#4ECDC4'
    ))
    
    fig.add_trace(go.Bar(
        name='Carbs',
        x=food_names,
        y=carbs,
        marker_color='#45B7D1'
    ))
    
    fig.update_layout(
        title="Nutrition Comparison",
        xaxis_title="Foods",
        yaxis_title="Grams",
        barmode='group',
        height=400
    )
    
    return fig


def display_confidence_indicator(confidence: float) -> None:
    """
    Display confidence level with visual indicator.
    
    Args:
        confidence: Confidence score (0-1)
    """
    # Convert to percentage
    confidence_pct = confidence * 100
    
    # Determine color and emoji based on confidence
    if confidence >= 0.8:
        color = "green"
        emoji = "🟢"
        level = "High"
    elif confidence >= 0.6:
        color = "orange"
        emoji = "🟡"
        level = "Medium"
    else:
        color = "red"
        emoji = "🔴"
        level = "Low"
    
    # Display confidence
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown(f"### {emoji}")
    
    with col2:
        st.markdown(f"**Confidence: {level}**")
        st.progress(confidence)
        st.caption(f"{confidence_pct:.1f}% confidence in prediction")


def create_nutrition_table(nutrition_data: Dict, portion_weight: float = 100) -> pd.DataFrame:
    """
    Create a detailed nutrition facts table.
    
    Args:
        nutrition_data: Dictionary containing nutrition information
        portion_weight: Weight of the portion in grams
        
    Returns:
        Pandas DataFrame with nutrition facts
    """
    if not nutrition_data:
        return pd.DataFrame()
    
    # Calculate per 100g values
    factor = 100 / portion_weight if portion_weight > 0 else 1
    
    nutrition_facts = [
        {
            "Nutrient": "Calories",
            "Per Portion": f"{nutrition_data.get('calories', 0):.1f}",
            "Per 100g": f"{nutrition_data.get('calories', 0) * factor:.1f}",
            "Unit": "kcal",
            "% Daily Value*": f"{(nutrition_data.get('calories', 0) / 2000) * 100:.1f}%"
        },
        {
            "Nutrient": "Protein",
            "Per Portion": f"{nutrition_data.get('protein', 0):.1f}",
            "Per 100g": f"{nutrition_data.get('protein', 0) * factor:.1f}",
            "Unit": "g",
            "% Daily Value*": f"{(nutrition_data.get('protein', 0) / 50) * 100:.1f}%"
        },
        {
            "Nutrient": "Total Fat",
            "Per Portion": f"{nutrition_data.get('fat', 0):.1f}",
            "Per 100g": f"{nutrition_data.get('fat', 0) * factor:.1f}",
            "Unit": "g",
            "% Daily Value*": f"{(nutrition_data.get('fat', 0) / 65) * 100:.1f}%"
        },
        {
            "Nutrient": "Carbohydrates",
            "Per Portion": f"{nutrition_data.get('carbs', 0):.1f}",
            "Per 100g": f"{nutrition_data.get('carbs', 0) * factor:.1f}",
            "Unit": "g",
            "% Daily Value*": f"{(nutrition_data.get('carbs', 0) / 300) * 100:.1f}%"
        }
    ]
    
    return pd.DataFrame(nutrition_facts)


def display_dietary_recommendations(nutrition_data: Dict, user_goals: Dict = None) -> None:
    """
    Display dietary recommendations based on nutrition data.
    
    Args:
        nutrition_data: Dictionary containing nutrition information
        user_goals: Dictionary containing user dietary goals
    """
    if not nutrition_data:
        return
    
    st.subheader("💡 Dietary Insights")
    
    calories = nutrition_data.get('calories', 0)
    protein = nutrition_data.get('protein', 0)
    fat = nutrition_data.get('fat', 0)
    carbs = nutrition_data.get('carbs', 0)
    
    recommendations = []
    
    # Calorie recommendations
    if calories > 500:
        recommendations.append("🔥 High calorie food - consider portion control")
    elif calories < 100:
        recommendations.append("🍃 Low calorie option - good for weight management")
    
    # Protein recommendations
    if protein > 20:
        recommendations.append("💪 Excellent protein source - great for muscle building")
    elif protein < 5:
        recommendations.append("🥗 Low protein - consider pairing with protein-rich foods")
    
    # Fat recommendations
    if fat > 20:
        recommendations.append("🧈 High fat content - consume in moderation")
    elif fat < 5:
        recommendations.append("🌱 Low fat option - heart-healthy choice")
    
    # Carb recommendations
    if carbs > 30:
        recommendations.append("🍞 High carbohydrate content - good for energy")
    elif carbs < 10:
        recommendations.append("🥩 Low carb option - suitable for keto diets")
    
    # Display recommendations
    if recommendations:
        for rec in recommendations:
            st.info(rec)
    else:
        st.info("🍽️ Balanced nutrition profile")
    
    # Meal timing suggestions
    st.subheader("⏰ Meal Timing Suggestions")
    
    if calories > 400:
        st.write("🌅 **Best for:** Main meals (breakfast, lunch, dinner)")
    elif calories > 200:
        st.write("🍎 **Best for:** Substantial snacks or light meals")
    else:
        st.write("🥜 **Best for:** Light snacks between meals")


# Example usage
if __name__ == "__main__":
    # Test components
    sample_nutrition = {
        'calories': 250,
        'protein': 15,
        'fat': 8,
        'carbs': 30
    }
    
    print("Frontend components loaded successfully!")
    print(f"Sample nutrition data: {sample_nutrition}")
