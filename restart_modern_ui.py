#!/usr/bin/env python3
"""
Restart DemoCal with the new modern UI.
"""

import subprocess
import sys
import time
import os
import signal

def kill_existing_streamlit():
    """Kill any existing streamlit processes."""
    try:
        # Kill streamlit processes
        subprocess.run(["pkill", "-f", "streamlit"], check=False)
        print("🔄 Stopped existing Streamlit processes")
        time.sleep(2)
    except Exception as e:
        print(f"Note: {e}")

def start_modern_streamlit():
    """Start Streamlit with the modern UI."""
    try:
        print("🎨 Starting DemoCal with Modern UI...")
        print("=" * 50)
        print("✨ New Features:")
        print("  • Modern gradient design")
        print("  • Beautiful card layouts")
        print("  • Enhanced typography")
        print("  • Improved user experience")
        print("  • Responsive design")
        print("=" * 50)
        
        # Start streamlit
        cmd = [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--theme.base", "light",
            "--theme.primaryColor", "#667eea",
            "--theme.backgroundColor", "#ffffff",
            "--theme.secondaryBackgroundColor", "#f8f9ff"
        ]
        
        print("🚀 Starting server...")
        print("📱 App will be available at: http://localhost:8501")
        print("🛑 Press Ctrl+C to stop")
        print()
        
        # Run streamlit
        subprocess.run(cmd)
        
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    kill_existing_streamlit()
    start_modern_streamlit()
