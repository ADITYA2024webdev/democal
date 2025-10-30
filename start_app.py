#!/usr/bin/env python3
"""
Script to start the DemoCal Streamlit app.
"""

import subprocess
import sys
import os
from pathlib import Path

def start_streamlit_app():
    """Start the Streamlit app."""
    try:
        # Change to the app directory
        app_dir = Path(__file__).parent
        os.chdir(app_dir)
        
        # Command to run streamlit
        cmd = [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0",
            "--server.headless", "false"
        ]
        
        print("Starting DemoCal Streamlit App...")
        print(f"Command: {' '.join(cmd)}")
        print("=" * 60)
        
        # Start the process
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Print output in real-time
        for line in process.stdout:
            print(line.rstrip())
            
            # Check if the server has started
            if "You can now view your Streamlit app in your browser" in line:
                print("\n🎉 DemoCal app is now running!")
                print("Open your browser and go to: http://localhost:8501")
                print("=" * 60)
        
        # Wait for process to complete
        process.wait()
        
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down DemoCal app...")
        if 'process' in locals():
            process.terminate()
    except Exception as e:
        print(f"❌ Error starting app: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(start_streamlit_app())
