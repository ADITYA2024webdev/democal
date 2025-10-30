#!/usr/bin/env python3
"""
Start the DemoCal Streamlit server.
"""

import subprocess
import sys
import time
import os
from pathlib import Path

def start_streamlit_server():
    """Start the Streamlit server."""
    try:
        # Change to the correct directory
        os.chdir(Path(__file__).parent)
        
        print("🍎 Starting DemoCal - YOLOv8 Food Detection App")
        print("=" * 60)
        print("📍 Working directory:", os.getcwd())
        print("🐍 Python version:", sys.version.split()[0])
        
        # Check if streamlit is available
        try:
            import streamlit
            print("✅ Streamlit version:", streamlit.__version__)
        except ImportError:
            print("❌ Streamlit not found. Installing...")
            subprocess.run([sys.executable, "-m", "pip", "install", "streamlit"], check=True)
            import streamlit
            print("✅ Streamlit installed:", streamlit.__version__)
        
        # Check if app.py exists
        if not Path("app.py").exists():
            print("❌ app.py not found in current directory")
            return False
        
        print("✅ app.py found")
        
        # Start the server
        print("\n🚀 Starting Streamlit server...")
        print("📱 App will be available at: http://localhost:8501")
        print("🛑 Press Ctrl+C to stop the server")
        print("=" * 60)
        
        # Run streamlit
        cmd = [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "false"
        ]
        
        print("Command:", " ".join(cmd))
        print()
        
        # Start the process
        process = subprocess.run(cmd, check=False)
        
        return process.returncode == 0
        
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped by user")
        return True
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return False

if __name__ == "__main__":
    success = start_streamlit_server()
    sys.exit(0 if success else 1)
