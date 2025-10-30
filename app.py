"""
DemoCal - AI-Driven Calorie & Nutrition Estimator
Main Streamlit Application Entry Point
"""

import streamlit as st
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from PIL import Image
import io

# Add src to Python path
src_path = Path(__file__).parent / "src"
sys.path.append(str(src_path))

from src.utils.config import get_config, setup_directories
from src.inference.predictor import FoodPredictor
from src.inference.visualization import FoodDetectionVisualizer
from src.utils.cooking_methods import CookingMethodAdjuster, CookingMethod
from src.utils.meal_logger import MealLogger
from src.utils.calorie_planner import CaloriePlanner, Gender, ActivityLevel, Goal
# from src.inference.utils import postprocess_predictions  # Not needed for YOLO

# Page configuration
st.set_page_config(
    page_title="DemoCal - AI Nutrition Estimator",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Modern CSS styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Styles */
    .main {
        padding: 0rem 1rem;
    }

    /* Custom font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }

    .main-header h1 {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }

    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.2rem;
        margin: 0.5rem 0 0 0;
        font-weight: 300;
    }

    /* Card styling */
    .custom-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid rgba(0,0,0,0.05);
        margin-bottom: 1rem;
    }

    /* Upload area styling */
    .upload-area {
        border: 2px dashed #667eea;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        background: linear-gradient(135deg, rgba(102,126,234,0.05) 0%, rgba(118,75,162,0.05) 100%);
        transition: all 0.3s ease;
    }

    .upload-area:hover {
        border-color: #764ba2;
        background: linear-gradient(135deg, rgba(102,126,234,0.1) 0%, rgba(118,75,162,0.1) 100%);
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102,126,234,0.3);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.4);
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f8f9ff 0%, #e8ecff 100%);
    }

    /* Metric cards */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        text-align: center;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
        margin: 0;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin: 0;
        font-weight: 500;
    }

    /* Success/Error messages */
    .success-message {
        background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(76,175,80,0.3);
    }

    .error-message {
        background: linear-gradient(135deg, #f44336 0%, #d32f2f 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px rgba(244,67,54,0.3);
    }

    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }

    /* Slider styling */
    .stSlider > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background: white;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        border: 1px solid rgba(0,0,0,0.1);
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Image styling */
    .uploaded-image {
        border-radius: 12px;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        margin: 1rem 0;
    }

    /* Animation for loading */
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }

    .loading {
        animation: pulse 2s infinite;
    }

    /* Responsive design */
    @media (max-width: 768px) {
        .main-header h1 {
            font-size: 2rem;
        }

        .main-header p {
            font-size: 1rem;
        }

        .custom-card {
            padding: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    """Load the YOLOv8 food predictor (cached)."""
    try:
        models_dir = Path('models')
        yolo_model_path = models_dir / 'yolo' / 'food_yolo.pt'
        class_names_path = models_dir / 'class_names.json'

        # Check if custom YOLO model exists
        if not yolo_model_path.exists():
            st.info("Custom YOLO model not found. Using pre-trained YOLOv8 model.")
            yolo_model_path = None

        if not class_names_path.exists():
            st.info("Class names file not found. Using default food classes.")
            class_names_path = None

        predictor = FoodPredictor(
            yolo_model_path=str(yolo_model_path) if yolo_model_path else None,
            nutrition_model_path=None,  # Not used with YOLO
            class_names_path=str(class_names_path) if class_names_path else None
        )
        return predictor, True
    except Exception as e:
        st.error(f"Error loading YOLOv8 predictor: {e}")
        # Return default predictor for demo
        return FoodPredictor(), False


def create_nutrition_chart(nutrition_data):
    """Create nutrition visualization charts."""
    if not nutrition_data:
        return None, None

    # Macronutrient pie chart
    macros = {
        'Protein': nutrition_data.get('protein', 0),
        'Fat': nutrition_data.get('fat', 0),
        'Carbs': nutrition_data.get('carbs', 0)
    }

    # Calculate calories from macros
    macro_calories = {
        'Protein': macros['Protein'] * 4,
        'Fat': macros['Fat'] * 9,
        'Carbs': macros['Carbs'] * 4
    }

    # Pie chart
    fig_pie = px.pie(
        values=list(macro_calories.values()),
        names=list(macro_calories.keys()),
        title="Macronutrient Distribution (Calories)",
        color_discrete_map={
            'Protein': '#FF6B6B',
            'Fat': '#4ECDC4',
            'Carbs': '#45B7D1'
        }
    )

    # Bar chart
    fig_bar = px.bar(
        x=list(macros.keys()),
        y=list(macros.values()),
        title="Macronutrients (grams)",
        color=list(macros.keys()),
        color_discrete_map={
            'Protein': '#FF6B6B',
            'Fat': '#4ECDC4',
            'Carbs': '#45B7D1'
        }
    )
    fig_bar.update_layout(showlegend=False)

    return fig_pie, fig_bar


def display_prediction_results(prediction, image):
    """Display prediction results with visualizations."""
    if prediction.get('error'):
        st.error(f"Prediction Error: {prediction.get('error_message', 'Unknown error')}")
        return

    # Initialize visualizer
    visualizer = FoodDetectionVisualizer()

    # Get detections from prediction
    detections = prediction.get('detections', [])

    # Display prominent header with detected food
    if detections:
        food_names = [d['class_name'].replace('_', ' ').title() for d in detections]
        if len(food_names) == 1:
            st.success(f"### ✅ Detected: **{food_names[0]}**")
        else:
            st.success(f"### ✅ Detected {len(food_names)} items: **{', '.join(food_names)}**")
    elif 'predicted_class_name' in prediction:
        food_name = prediction['predicted_class_name'].replace('_', ' ').title()
        st.success(f"### ✅ Detected: **{food_name}**")

    # Main prediction info
    st.subheader("🔍 Food Detection Results")

    # Create annotated image if we have detections
    if detections:
        image_array = np.array(image)
        annotated_image = visualizer.draw_detections(
            image_array,
            detections,
            show_confidence=True,
            show_labels=True
        )
    else:
        annotated_image = image

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Original Image", use_column_width=True)

    with col2:
        st.image(annotated_image, caption="Detected Food Items", use_column_width=True)

    # Display detection summary with prominent food identification
    st.markdown("---")

    if detections:
        st.markdown("### 🍽️ Identified Food Items")

        # Create a more prominent display
        for idx, detection in enumerate(detections, 1):
            class_name = detection['class_name'].replace('_', ' ').title()
            confidence = detection['confidence']

            # Confidence indicator and color
            if confidence > 0.8:
                indicator = "🟢"
                conf_color = "green"
            elif confidence > 0.6:
                indicator = "🟡"
                conf_color = "orange"
            else:
                indicator = "🔴"
                conf_color = "red"

            # Display in a nice box format
            st.markdown(f"""
            <div style="padding: 15px; border-radius: 10px; background-color: #f0f2f6; margin: 10px 0;">
                <h3 style="margin: 0; color: #1f1f1f;">
                    {indicator} Item #{idx}: <span style="color: #0066cc;">{class_name}</span>
                </h3>
                <p style="margin: 5px 0 0 0; color: {conf_color}; font-weight: bold;">
                    Confidence: {confidence:.1%}
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Summary count
        st.info(f"✅ **Total items detected: {len(detections)}**")

    else:
        # Fallback to old prediction format
        if 'top_predictions' in prediction:
            st.markdown("### 🍽️ Identified Food Items")
            # Multiple predictions
            for i, pred in enumerate(prediction['top_predictions'][:3]):
                confidence = pred.get('confidence', 0)
                class_name = pred.get('class_name', 'Unknown').replace('_', ' ').title()

                # Confidence indicator
                if confidence > 0.8:
                    indicator = "🟢"
                    conf_color = "green"
                elif confidence > 0.6:
                    indicator = "🟡"
                    conf_color = "orange"
                else:
                    indicator = "🔴"
                    conf_color = "red"

                st.markdown(f"""
                <div style="padding: 15px; border-radius: 10px; background-color: #f0f2f6; margin: 10px 0;">
                    <h3 style="margin: 0; color: #1f1f1f;">
                        {indicator} {class_name}
                    </h3>
                    <p style="margin: 5px 0 0 0; color: {conf_color}; font-weight: bold;">
                        Confidence: {confidence:.1%}
                    </p>
                </div>
                """, unsafe_allow_html=True)
        else:
            # Single prediction
            st.markdown("### 🍽️ Identified Food Item")
            class_name = prediction.get('predicted_class_name', 'Unknown').replace('_', ' ').title()
            confidence = prediction.get('confidence', 0)

            if confidence > 0.8:
                indicator = "🟢"
                conf_color = "green"
            elif confidence > 0.6:
                indicator = "🟡"
                conf_color = "orange"
            else:
                indicator = "🔴"
                conf_color = "red"

            st.markdown(f"""
            <div style="padding: 20px; border-radius: 10px; background-color: #f0f2f6; margin: 10px 0;">
                <h2 style="margin: 0; color: #1f1f1f;">
                    {indicator} {class_name}
                </h2>
                <p style="margin: 10px 0 0 0; color: {conf_color}; font-weight: bold; font-size: 18px;">
                    Confidence: {confidence:.1%}
                </p>
            </div>
            """, unsafe_allow_html=True)

    # Nutrition information
    st.subheader("📊 Nutritional Information")

    # Get nutrition data
    nutrition_data = None
    if 'portion_nutrition' in prediction:
        nutrition_data = prediction['portion_nutrition']
    elif 'best_prediction' in prediction and prediction['best_prediction']:
        nutrition_data = prediction['best_prediction'].get('portion_nutrition')
    elif 'nutrition' in prediction:
        nutrition_data = prediction['nutrition']

    if nutrition_data:
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            calories = nutrition_data.get('calories', 0)
            st.metric("Calories", f"{calories:.0f}", "kcal")

        with col2:
            protein = nutrition_data.get('protein', 0)
            st.metric("Protein", f"{protein:.1f}", "g")

        with col3:
            fat = nutrition_data.get('fat', 0)
            st.metric("Fat", f"{fat:.1f}", "g")

        with col4:
            carbs = nutrition_data.get('carbs', 0)
            st.metric("Carbs", f"{carbs:.1f}", "g")

        # Charts
        fig_pie, fig_bar = create_nutrition_chart(nutrition_data)

        if fig_pie and fig_bar:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(fig_pie, use_container_width=True)
            with col2:
                st.plotly_chart(fig_bar, use_container_width=True)

        # Detailed nutrition table
        with st.expander("📋 Detailed Nutrition Facts"):
            nutrition_df = pd.DataFrame([
                {"Nutrient": "Calories", "Amount": f"{calories:.1f}", "Unit": "kcal"},
                {"Nutrient": "Protein", "Amount": f"{protein:.1f}", "Unit": "g"},
                {"Nutrient": "Fat", "Amount": f"{fat:.1f}", "Unit": "g"},
                {"Nutrient": "Carbohydrates", "Amount": f"{carbs:.1f}", "Unit": "g"},
            ])
            st.dataframe(nutrition_df, use_container_width=True)


def display_diet_plan_results(diet_plan):
    """Display comprehensive diet plan results."""
    st.markdown("<br>", unsafe_allow_html=True)

    # User Profile Summary
    st.markdown("""
    <div class="custom-card">
        <h3 style="color: #667eea; margin-top: 0;">👤 Your Profile Summary</h3>
    </div>
    """, unsafe_allow_html=True)

    profile = diet_plan['nutritional_requirements']
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{profile['bmi']}</p>
            <p class="metric-label">BMI ({profile['bmi_category']})</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{profile['bmr']:.0f}</p>
            <p class="metric-label">BMR (calories)</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{profile['daily_calories']:.0f}</p>
            <p class="metric-label">Daily Calories</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{profile['water_requirement']}L</p>
            <p class="metric-label">Water Intake</p>
        </div>
        """, unsafe_allow_html=True)

    # Daily Meal Plan
    st.markdown("""
    <div class="custom-card">
        <h3 style="color: #667eea; margin-top: 0;">🍽️ Your Daily Meal Plan</h3>
    </div>
    """, unsafe_allow_html=True)

    meals = diet_plan['daily_meal_plan']

    # Breakfast
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### 🌅 Breakfast")
        st.markdown(f"**{meals['breakfast']['name']}**")
        st.markdown(f"📊 {meals['breakfast']['calories']} calories")
        st.markdown(f"🥩 {meals['breakfast']['protein']}g protein")
        st.markdown(f"🍞 {meals['breakfast']['carbs']}g carbs")
        st.markdown(f"🧈 {meals['breakfast']['fat']}g fat")
    with col2:
        st.markdown("#### Description")
        st.markdown(meals['breakfast']['description'])
        st.markdown(f"**Serving Size:** {meals['breakfast']['serving_size']}")

    st.markdown("---")

    # Lunch
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### 🌞 Lunch")
        st.markdown(f"**{meals['lunch']['name']}**")
        st.markdown(f"📊 {meals['lunch']['calories']} calories")
        st.markdown(f"🥩 {meals['lunch']['protein']}g protein")
        st.markdown(f"🍞 {meals['lunch']['carbs']}g carbs")
        st.markdown(f"🧈 {meals['lunch']['fat']}g fat")
    with col2:
        st.markdown("#### Description")
        st.markdown(meals['lunch']['description'])
        st.markdown(f"**Serving Size:** {meals['lunch']['serving_size']}")

    st.markdown("---")

    # Snack
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### 🍎 Snack")
        st.markdown(f"**{meals['snack']['name']}**")
        st.markdown(f"📊 {meals['snack']['calories']} calories")
        st.markdown(f"🥩 {meals['snack']['protein']}g protein")
        st.markdown(f"🍞 {meals['snack']['carbs']}g carbs")
        st.markdown(f"🧈 {meals['snack']['fat']}g fat")
    with col2:
        st.markdown("#### Description")
        st.markdown(meals['snack']['description'])
        st.markdown(f"**Serving Size:** {meals['snack']['serving_size']}")

    st.markdown("---")

    # Dinner
    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("### 🌙 Dinner")
        st.markdown(f"**{meals['dinner']['name']}**")
        st.markdown(f"📊 {meals['dinner']['calories']} calories")
        st.markdown(f"🥩 {meals['dinner']['protein']}g protein")
        st.markdown(f"🍞 {meals['dinner']['carbs']}g carbs")
        st.markdown(f"🧈 {meals['dinner']['fat']}g fat")
    with col2:
        st.markdown("#### Description")
        st.markdown(meals['dinner']['description'])
        st.markdown(f"**Serving Size:** {meals['dinner']['serving_size']}")

    # Daily Totals
    st.markdown("""
    <div class="custom-card">
        <h3 style="color: #667eea; margin-top: 0;">📈 Daily Nutrition Summary</h3>
    </div>
    """, unsafe_allow_html=True)

    totals = meals['totals']
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{totals['calories']}</p>
            <p class="metric-label">Total Calories</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{totals['protein']}g</p>
            <p class="metric-label">Total Protein</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{totals['carbs']}g</p>
            <p class="metric-label">Total Carbs</p>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <p class="metric-value">{totals['fat']}g</p>
            <p class="metric-label">Total Fat</p>
        </div>
        """, unsafe_allow_html=True)

    # Tips and Recommendations
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #667eea; margin-top: 0;">💧 Hydration Tips</h4>
        </div>
        """, unsafe_allow_html=True)
        for tip in diet_plan['hydration_tips']:
            st.markdown(f"• {tip}")

    with col2:
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #667eea; margin-top: 0;">🏃‍♂️ Lifestyle Tips</h4>
        </div>
        """, unsafe_allow_html=True)
        for tip in diet_plan['lifestyle_tips'][:5]:  # Show first 5 tips
            st.markdown(f"• {tip}")

    # Medical Considerations
    if diet_plan['medical_considerations']:
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #667eea; margin-top: 0;">🏥 Medical Considerations</h4>
        </div>
        """, unsafe_allow_html=True)
        for consideration in diet_plan['medical_considerations']:
            st.markdown(f"• {consideration}")


def main():
    """Main application entry point."""
    # Load configuration
    config = get_config()

    # Setup directories
    setup_directories(config)

    # Configure Streamlit page
    st.set_page_config(
        page_title=config.get('streamlit.page_title', 'DemoCal'),
        page_icon=config.get('streamlit.page_icon', '🍎'),
        layout=config.get('streamlit.layout', 'wide'),
        initial_sidebar_state=config.get('streamlit.sidebar_state', 'expanded')
    )

    # Load predictor
    predictor, models_loaded = load_predictor()

    # Modern header with gradient background
    st.markdown("""
    <div class="main-header">
        <h1>🍎 DemoCal</h1>
        <p>AI-Powered Nutrition Analysis • YOLOv8 Food Detection • Instant Results</p>
    </div>
    """, unsafe_allow_html=True)

    # Model status indicator with modern styling
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if models_loaded:
            st.markdown("""
            <div class="success-message">
                <strong>🚀 AI Models Ready</strong><br>
                YOLOv8 food detection system loaded and ready for analysis
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="error-message">
                <strong>⚠️ Demo Mode Active</strong><br>
                Using fallback system - train custom models for better accuracy
            </div>
            """, unsafe_allow_html=True)

    # Modern Sidebar
    with st.sidebar:
        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">🚀 Features</h3>
            <div style="line-height: 1.8;">
                <div style="margin: 0.5rem 0;"><strong>🔍 Food Detection</strong><br><small>YOLOv8 AI recognition</small></div>
                <div style="margin: 0.5rem 0;"><strong>📊 Calorie Analysis</strong><br><small>Instant nutrition facts</small></div>
                <div style="margin: 0.5rem 0;"><strong>🥗 Macro Breakdown</strong><br><small>Protein, fats, carbs</small></div>
                <div style="margin: 0.5rem 0;"><strong>⚡ Real-time</strong><br><small>Sub-2-second processing</small></div>
                <div style="margin: 0.5rem 0;"><strong>🇮🇳 Indian Foods</strong><br><small>Specialized recognition</small></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">⚙️ Settings</h3>
        </div>
        """, unsafe_allow_html=True)

        portion_weight = st.slider(
            "🍽️ Portion Weight (grams)",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
            help="Adjust the weight of your food portion for accurate nutrition calculation"
        )

        show_top_predictions = st.checkbox(
            "📊 Show top 3 predictions",
            value=False,
            help="Display multiple food predictions with confidence scores"
        )

        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">ℹ️ How to Use</h3>
            <div style="line-height: 1.8;">
                <div style="margin: 0.8rem 0; padding: 0.5rem; background: #f8f9ff; border-radius: 6px;">
                    <strong>1.</strong> 📸 Upload food image
                </div>
                <div style="margin: 0.8rem 0; padding: 0.5rem; background: #f8f9ff; border-radius: 6px;">
                    <strong>2.</strong> ⚖️ Adjust portion weight
                </div>
                <div style="margin: 0.8rem 0; padding: 0.5rem; background: #f8f9ff; border-radius: 6px;">
                    <strong>3.</strong> 🔍 Analyze nutrition
                </div>
                <div style="margin: 0.8rem 0; padding: 0.5rem; background: #f8f9ff; border-radius: 6px;">
                    <strong>4.</strong> 📊 View detailed results
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">🔍 Food Search</h3>
        </div>
        """, unsafe_allow_html=True)

        search_query = st.text_input("🔎 Search food database:", placeholder="e.g., biryani, chicken, dosa")
        if search_query:
            with st.spinner("Searching..."):
                search_results = predictor.search_food(search_query, limit=5)
                if search_results:
                    st.markdown("**🎯 Search Results:**")
                    for result in search_results:
                        st.markdown(f"• **{result['name']}** ({result['category']}) - {result['calories_per_100g']:.0f} kcal/100g")
                else:
                    st.markdown("❌ No results found")

    # Main content area with modern tabs
    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📸 Single Image Analysis",
        "📁 Batch Processing",
        "🍽️ Diet Plan Generator",
        "📊 Nutrition Dashboard",
        "📝 Meal Logger",
        "👤 Calorie Planner"
    ])

    with tab1:
        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">📸 Upload Food Image</h3>
            <div class="upload-area">
                <h4 style="color: #667eea; margin: 0;">Drag & Drop or Click to Upload</h4>
                <p style="color: #666; margin: 0.5rem 0 0 0;">Supports JPG, PNG, WebP formats • Max 200MB</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose a food image...",
            type=['jpg', 'jpeg', 'png', 'webp'],
            help="Upload a clear image of your food for best results",
            label_visibility="collapsed"
        )

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)

        col1, col2 = st.columns([1, 2])

        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)

            # Analysis button
            if st.button("🔍 Analyze Nutrition", type="primary", use_container_width=True):
                with st.spinner("🤖 AI is analyzing your food... This may take a few seconds."):
                    try:
                        # Convert PIL image to numpy array
                        image_array = np.array(image)

                        # Make prediction
                        top_k = 3 if show_top_predictions else 1
                        prediction = predictor.predict(image_array, portion_weight, top_k)

                        # Store prediction in session state
                        st.session_state.prediction = prediction
                        st.session_state.analyzed_image = image
                        st.session_state.last_prediction = prediction  # For meal logger

                        st.success("✅ Analysis complete!")

                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")
                        st.info("� Try uploading a different image or check if models are properly loaded")

        with col2:
            # Display results if available
            if hasattr(st.session_state, 'prediction') and hasattr(st.session_state, 'analyzed_image'):
                display_prediction_results(st.session_state.prediction, st.session_state.analyzed_image)
            else:
                st.info("👈 Click 'Analyze Nutrition' to see results here")

    else:
        st.info("👆 Upload an image to get started")

        # Demo section
        st.header("� Try Demo Images")
        demo_col1, demo_col2, demo_col3 = st.columns(3)

        with demo_col1:
            if st.button("🍎 Apple Demo", use_container_width=True):
                st.info("Demo: Apple nutrition info would appear here")

        with demo_col2:
            if st.button("🍕 Pizza Demo", use_container_width=True):
                st.info("Demo: Pizza nutrition info would appear here")

        with demo_col3:
            if st.button("🥗 Salad Demo", use_container_width=True):
                st.info("Demo: Salad nutrition info would appear here")

    with tab3:
        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">🍽️ Personalized Diet Plan Generator</h3>
            <p>Get a customized diet plan based on your health profile and goals</p>
        </div>
        """, unsafe_allow_html=True)

        # User input form
        with st.form("diet_plan_form"):
            st.markdown("### 📋 Personal Information")

            col1, col2 = st.columns(2)
            with col1:
                height_cm = st.number_input("Height (cm)", min_value=100, max_value=250, value=170, step=1)
                weight_kg = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70, step=1)
                age = st.number_input("Age (years)", min_value=10, max_value=100, value=25, step=1)

            with col2:
                gender = st.selectbox("Gender", ["Male", "Female"])
                dietary_preference = st.selectbox("Dietary Preference", ["Vegetarian", "Non-Vegetarian"])
                goal = st.selectbox("Goal", ["Weight Loss", "Weight Gain", "Maintenance"])

            st.markdown("### 🏥 Medical Information")
            medical_conditions = st.multiselect(
                "Medical Conditions (if any)",
                ["None", "Diabetes", "Thyroid", "Hypertension"],
                default=["None"]
            )

            # Submit button
            submitted = st.form_submit_button("🍽️ Generate My Diet Plan", use_container_width=True)

            if submitted:
                with st.spinner("🤖 Creating your personalized diet plan..."):
                    try:
                        # Import diet planner
                        import sys
                        from pathlib import Path
                        sys.path.append(str(Path(__file__).parent / "src"))

                        from diet_planner.diet_planner import generate_personalized_diet_plan

                        # Convert inputs
                        gender_str = gender.lower()
                        dietary_str = dietary_preference.lower().replace("-", "_")
                        goal_str = goal.lower().replace(" ", "_")
                        medical_list = [condition.lower() for condition in medical_conditions if condition != "None"]
                        if not medical_list:
                            medical_list = ["none"]

                        # Generate diet plan
                        diet_plan = generate_personalized_diet_plan(
                            height_cm=float(height_cm),
                            weight_kg=float(weight_kg),
                            age=int(age),
                            gender=gender_str,
                            dietary_preference=dietary_str,
                            goal=goal_str,
                            medical_conditions=medical_list
                        )

                        # Store in session state
                        st.session_state.diet_plan = diet_plan

                        st.success("✅ Your personalized diet plan is ready!")

                    except Exception as e:
                        st.error(f"❌ Error generating diet plan: {str(e)}")
                        st.info("💡 Please check your inputs and try again")

        # Display diet plan if available
        if hasattr(st.session_state, 'diet_plan') and st.session_state.diet_plan:
            display_diet_plan_results(st.session_state.diet_plan)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 3rem; color: #666;">
                <h4>🎯 Ready to Create Your Diet Plan</h4>
                <p>Fill out the form above to get your personalized nutrition recommendations</p>
            </div>
            """, unsafe_allow_html=True)

    with tab4:
        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">📊 Nutrition Dashboard</h3>
            <p>Track your daily nutrition intake and goals</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #666;">
            <h4>🚧 Coming Soon</h4>
            <p>Daily nutrition tracking and goal setting features</p>
        </div>
        """, unsafe_allow_html=True)

    with tab5:
        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">📝 Daily Meal Logger</h3>
            <p>Track all your meals and monitor daily calorie intake</p>
        </div>
        """, unsafe_allow_html=True)

        # Initialize meal logger
        meal_logger = MealLogger()

        # Display daily summary at the top
        st.subheader("📊 Today's Summary")
        daily_summary = meal_logger.get_daily_summary()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Calories", f"{daily_summary['total_calories']:.0f}")
        with col2:
            st.metric("Protein", f"{daily_summary['total_protein']:.0f}g")
        with col3:
            st.metric("Fat", f"{daily_summary['total_fat']:.0f}g")
        with col4:
            st.metric("Carbs", f"{daily_summary['total_carbs']:.0f}g")

        # Show remaining calories if goal is set
        if 'remaining_calories' in daily_summary:
            progress = daily_summary['calories_percentage'] / 100
            st.progress(min(progress, 1.0))

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Target Calories", f"{daily_summary['target_calories']:.0f}")
            with col2:
                remaining = daily_summary['remaining_calories']
                delta_color = "normal" if remaining >= 0 else "inverse"
                st.metric("Remaining", f"{remaining:.0f}", delta=f"{remaining:.0f} cal")

        st.markdown("---")

        # Log new meal section
        st.subheader("➕ Log New Meal")

        # Check if there's a prediction in session state
        if 'last_prediction' in st.session_state and st.session_state.last_prediction:
            st.info("💡 Use the detected food from your last analysis or enter manually below")

            if st.button("📥 Use Last Detection"):
                pred = st.session_state.last_prediction
                st.session_state.meal_food_name = pred.get('predicted_class_name', '')
                st.session_state.meal_calories = pred.get('portion_nutrition', {}).get('calories', 0)
                st.session_state.meal_protein = pred.get('portion_nutrition', {}).get('protein', 0)
                st.session_state.meal_fat = pred.get('portion_nutrition', {}).get('fat', 0)
                st.session_state.meal_carbs = pred.get('portion_nutrition', {}).get('carbs', 0)
                st.session_state.meal_weight = pred.get('portion_nutrition', {}).get('weight_grams', 100)

        col1, col2 = st.columns(2)

        with col1:
            food_name = st.text_input("Food Name", value=st.session_state.get('meal_food_name', ''))
            meal_type = st.selectbox("Meal Type", ["breakfast", "lunch", "dinner", "snack"])
            cooking_method = st.selectbox("Cooking Method", CookingMethodAdjuster.get_all_methods())

        with col2:
            calories = st.number_input("Calories", min_value=0.0, value=float(st.session_state.get('meal_calories', 0)))
            protein = st.number_input("Protein (g)", min_value=0.0, value=float(st.session_state.get('meal_protein', 0)))
            fat = st.number_input("Fat (g)", min_value=0.0, value=float(st.session_state.get('meal_fat', 0)))
            carbs = st.number_input("Carbs (g)", min_value=0.0, value=float(st.session_state.get('meal_carbs', 0)))
            weight = st.number_input("Weight (g)", min_value=0.0, value=float(st.session_state.get('meal_weight', 100)))

        # Cooking method adjustment
        if cooking_method != "raw":
            st.info(f"🍳 Cooking method: {cooking_method.replace('_', ' ').title()}")
            method_enum = CookingMethodAdjuster.get_method_from_string(cooking_method)
            adjusted = CookingMethodAdjuster.adjust_nutrition(
                calories, protein, fat, carbs, method_enum, weight
            )

            st.markdown(f"""
            **Adjusted Nutrition (after {cooking_method.replace('_', ' ')}):**
            - Calories: {adjusted['calories']:.0f} kcal (+{adjusted['calories'] - calories:.0f})
            - Fat: {adjusted['fat']:.1f}g (+{adjusted['oil_added_grams']:.1f}g oil)
            - {adjusted['description']}
            """)

            use_adjusted = st.checkbox("Use adjusted values", value=True)
            if use_adjusted:
                calories = adjusted['calories']
                protein = adjusted['protein']
                fat = adjusted['fat']
                carbs = adjusted['carbs']

        notes = st.text_area("Notes (optional)")

        if st.button("💾 Log Meal", type="primary"):
            if food_name:
                meal_id = meal_logger.log_meal(
                    food_name=food_name,
                    calories=calories,
                    protein=protein,
                    fat=fat,
                    carbs=carbs,
                    weight_grams=weight,
                    meal_type=meal_type,
                    cooking_method=cooking_method,
                    notes=notes
                )
                st.success(f"✅ Meal logged successfully! (ID: {meal_id})")
                st.rerun()
            else:
                st.error("Please enter a food name")

        st.markdown("---")

        # Display today's meals
        st.subheader("🍽️ Today's Meals")

        if daily_summary['meals']:
            for meal in daily_summary['meals']:
                with st.expander(f"{meal['meal_type'].title()}: {meal['food_name']} - {meal['calories']:.0f} cal"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Protein:** {meal['protein']:.1f}g")
                        st.write(f"**Fat:** {meal['fat']:.1f}g")
                    with col2:
                        st.write(f"**Carbs:** {meal['carbs']:.1f}g")
                        st.write(f"**Weight:** {meal['weight_grams']:.0f}g")
                    if meal['cooking_method']:
                        st.write(f"**Cooking:** {meal['cooking_method'].replace('_', ' ').title()}")
                    st.caption(f"Logged at: {meal['timestamp']}")
        else:
            st.info("No meals logged today. Start by logging your first meal!")

    with tab6:
        st.markdown("""
        <div class="custom-card">
            <h3 style="color: #667eea; margin-top: 0;">👤 Personalized Calorie Planner</h3>
            <p>Calculate your BMR, TDEE, and personalized calorie targets</p>
        </div>
        """, unsafe_allow_html=True)

        planner = CaloriePlanner()

        st.subheader("📝 Your Profile")

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age (years)", min_value=10, max_value=120, value=30)
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=70.0, step=0.5)
            height = st.number_input("Height (cm)", min_value=100.0, max_value=250.0, value=170.0, step=0.5)

        with col2:
            gender = st.selectbox("Gender", ["male", "female"])
            activity_level = st.selectbox("Activity Level", [
                ("sedentary", "Sedentary - Little or no exercise"),
                ("lightly_active", "Lightly Active - Light exercise 1-3 days/week"),
                ("moderately_active", "Moderately Active - Moderate exercise 3-5 days/week"),
                ("very_active", "Very Active - Hard exercise 6-7 days/week"),
                ("extremely_active", "Extremely Active - Very hard exercise & physical job")
            ], format_func=lambda x: x[1])

            goal = st.selectbox("Goal", [
                ("lose_aggressive", "Lose 1 kg/week (Aggressive)"),
                ("lose_moderate", "Lose 0.5 kg/week (Moderate)"),
                ("lose_slow", "Lose 0.25 kg/week (Slow)"),
                ("maintain", "Maintain Current Weight"),
                ("gain_slow", "Gain 0.25 kg/week (Slow)"),
                ("gain_moderate", "Gain 0.5 kg/week (Moderate)"),
                ("gain_aggressive", "Gain 1 kg/week (Aggressive)")
            ], format_func=lambda x: x[1])

        macro_split = st.selectbox("Macro Distribution", [
            ("balanced", "Balanced - 30% protein, 30% fat, 40% carbs"),
            ("high_protein", "High Protein - 40% protein, 30% fat, 30% carbs"),
            ("low_carb", "Low Carb - 35% protein, 45% fat, 20% carbs"),
            ("high_carb", "High Carb - 20% protein, 20% fat, 60% carbs")
        ], format_func=lambda x: x[1])

        if st.button("🧮 Calculate My Plan", type="primary"):
            plan = planner.create_personalized_plan(
                weight_kg=weight,
                height_cm=height,
                age=age,
                gender=gender,
                activity_level=activity_level[0],
                goal=goal[0],
                macro_split=macro_split[0]
            )

            st.success("✅ Your personalized plan is ready!")

            # Display BMI
            bmi, bmi_category = planner.get_bmi(weight, height)
            st.info(f"📊 Your BMI: {bmi} ({bmi_category})")

            st.markdown("---")

            # Display calculations
            st.subheader("🔢 Your Calculations")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("BMR", f"{plan['calculations']['bmr']:.0f} cal/day",
                         help="Basal Metabolic Rate - calories burned at rest")
            with col2:
                st.metric("TDEE", f"{plan['calculations']['tdee']:.0f} cal/day",
                         help="Total Daily Energy Expenditure - including activity")
            with col3:
                st.metric("Target Calories", f"{plan['calculations']['target_calories']:.0f} cal/day",
                         help="Your daily calorie target based on your goal")

            # Weight change estimate
            weight_change = plan['calculations']['estimated_weight_change_per_week_kg']
            if weight_change > 0:
                st.success(f"📈 Estimated weight gain: {weight_change:.2f} kg/week")
            elif weight_change < 0:
                st.success(f"📉 Estimated weight loss: {abs(weight_change):.2f} kg/week")
            else:
                st.info("⚖️ Maintaining current weight")

            st.markdown("---")

            # Macro targets
            st.subheader("🥗 Your Macro Targets")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Protein", f"{plan['macro_targets']['protein']:.0f}g/day")
            with col2:
                st.metric("Fat", f"{plan['macro_targets']['fat']:.0f}g/day")
            with col3:
                st.metric("Carbs", f"{plan['macro_targets']['carbs']:.0f}g/day")

            st.markdown("---")

            # Recommendations
            st.subheader("💡 Personalized Recommendations")
            for rec in plan['recommendations']:
                st.markdown(f"- {rec}")

            # Save to daily goals
            if st.button("💾 Set as Today's Goal"):
                meal_logger = MealLogger()
                meal_logger.set_daily_goal(
                    target_calories=plan['calculations']['target_calories'],
                    target_protein=plan['macro_targets']['protein'],
                    target_fat=plan['macro_targets']['fat'],
                    target_carbs=plan['macro_targets']['carbs']
                )
                st.success("✅ Goal saved! Check the Meal Logger tab to track your progress.")

    # Additional features
    st.markdown("---")

    # Batch analysis section
    with st.expander("📦 Batch Analysis (Multiple Images)"):
        st.markdown("Upload multiple food images for batch analysis")

        uploaded_files = st.file_uploader(
            "Choose multiple food images...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            accept_multiple_files=True,
            help="Upload multiple images to analyze them all at once"
        )

        if uploaded_files:
            st.write(f"Selected {len(uploaded_files)} images")

            if st.button("🔍 Analyze All Images", type="secondary"):
                with st.spinner(f"Analyzing {len(uploaded_files)} images..."):
                    try:
                        # Convert images to arrays
                        images = []
                        for file in uploaded_files:
                            img = Image.open(file)
                            images.append(np.array(img))

                        # Batch prediction
                        portion_weights = [portion_weight] * len(images)
                        results = predictor.batch_predict(images, portion_weights)

                        # Display results
                        st.subheader("📊 Batch Analysis Results")

                        total_calories = 0
                        for i, (result, file) in enumerate(zip(results, uploaded_files)):
                            with st.expander(f"Image {i+1}: {file.name}"):
                                col1, col2 = st.columns([1, 2])
                                with col1:
                                    img = Image.open(file)
                                    st.image(img, use_column_width=True)
                                with col2:
                                    display_prediction_results(result, img)

                                # Add to total calories
                                if 'portion_nutrition' in result:
                                    total_calories += result['portion_nutrition'].get('calories', 0)

                        st.metric("🔥 Total Calories", f"{total_calories:.0f} kcal")

                    except Exception as e:
                        st.error(f"❌ Batch analysis failed: {str(e)}")

    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🚀 Quick Start**")
        st.markdown("1. Upload food image\n2. Adjust portion size\n3. Get nutrition info")

    with col2:
        st.markdown("**🛠️ Tech Stack**")
        st.markdown("• TensorFlow/Keras\n• Streamlit\n• OpenCV\n• Plotly")

    with col3:
        st.markdown("**📊 Model Info**")
        if models_loaded:
            st.markdown("• Custom trained models\n• 100+ food classes\n• Real-time inference")
        else:
            st.markdown("• Demo models active\n• Train for better accuracy\n• See documentation")

    st.markdown(
        "<div style='text-align: center; color: #666; margin-top: 2rem;'>"
        "Built with ❤️ using Streamlit, TensorFlow, and OpenCV | "
        "DemoCal v1.0.0"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
