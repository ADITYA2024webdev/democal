"""
Script to run the DemoCal API server.
"""

import sys
import argparse
from pathlib import Path

# Add src and api to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))
sys.path.append(str(project_root / "api"))

from api.app import create_app
from utils.config import get_config


def main():
    """Main function to run the API server."""
    parser = argparse.ArgumentParser(description="Run DemoCal API server")
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind the server to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the server to (default: 8000)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = get_config()
    
    # Create Flask app
    app = create_app()
    
    # Override config with command line arguments
    host = args.host or config.get('api.host', '0.0.0.0')
    port = args.port or config.get('api.port', 8000)
    debug = args.debug or config.get('api.debug', False)
    
    print("🚀 Starting DemoCal API Server...")
    print(f"📡 Server: http://{host}:{port}")
    print(f"🔧 Debug mode: {debug}")
    print(f"📋 API endpoints:")
    print(f"   - Health check: http://{host}:{port}/health")
    print(f"   - API root: http://{host}:{port}/api/v1")
    print(f"   - Predict: http://{host}:{port}/api/v1/predict")
    print(f"   - Batch predict: http://{host}:{port}/api/v1/batch_predict")
    print(f"   - Search food: http://{host}:{port}/api/v1/search_food")
    print(f"   - Nutrition info: http://{host}:{port}/api/v1/nutrition_info")
    print(f"   - Status: http://{host}:{port}/api/v1/status")
    print("\n💡 Tip: Use the Streamlit app for a user-friendly interface:")
    print("   streamlit run app.py")
    print("\n🛑 Press Ctrl+C to stop the server")
    
    try:
        app.run(host=host, port=port, debug=debug)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Server error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
