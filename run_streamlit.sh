#!/bin/bash

# DemoCal Streamlit App Launcher
echo "🍎 Starting DemoCal - AI-Driven Calorie & Nutrition Estimator"
echo "============================================================"

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found. Please install Python 3.9 or later."
    exit 1
fi

# Check if streamlit is installed
python3 -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Streamlit not found. Installing..."
    pip3 install streamlit
fi

# Check if ultralytics is installed
python3 -c "import ultralytics" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ YOLOv8 (ultralytics) not found. Installing..."
    pip3 install ultralytics
fi

echo "✅ Dependencies checked"
echo "🚀 Starting Streamlit app..."
echo ""
echo "📱 The app will open in your browser at: http://localhost:8501"
echo "🛑 Press Ctrl+C to stop the server"
echo ""

# Start streamlit
python3 -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0
