"""Test package for DemoCal."""

import sys
from pathlib import Path

# Add src to Python path for testing
src_path = Path(__file__).parent.parent / "src"
sys.path.append(str(src_path))
