"""
Script to run all tests for DemoCal project.
"""

import sys
import subprocess
import argparse
from pathlib import Path


def run_command(command, description):
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"🧪 {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        print(f"✅ {description} - PASSED")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        return False


def main():
    """Main test runner function."""
    parser = argparse.ArgumentParser(description="Run DemoCal tests")
    parser.add_argument(
        "--test-type",
        choices=["unit", "integration", "api", "all"],
        default="all",
        help="Type of tests to run (default: all)"
    )
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Run tests with coverage report"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Run tests in verbose mode"
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip slow tests"
    )
    
    args = parser.parse_args()
    
    # Change to project root directory
    project_root = Path(__file__).parent.parent
    original_cwd = Path.cwd()
    
    try:
        import os
        os.chdir(project_root)
        
        print("🚀 Starting DemoCal Test Suite")
        print(f"📁 Project root: {project_root}")
        print(f"🎯 Test type: {args.test_type}")
        
        # Check if pytest is available
        try:
            import pytest
            print(f"✅ pytest version: {pytest.__version__}")
        except ImportError:
            print("❌ pytest not found. Installing...")
            subprocess.run([sys.executable, "-m", "pip", "install", "pytest", "pytest-cov"], check=True)
            import pytest
        
        # Build pytest command
        pytest_args = ["python", "-m", "pytest"]
        
        if args.verbose:
            pytest_args.append("-v")
        
        if args.coverage:
            pytest_args.extend(["--cov=src", "--cov-report=html", "--cov-report=term"])
        
        if args.fast:
            pytest_args.extend(["-m", "not slow"])
        
        # Determine which tests to run
        test_files = []
        
        if args.test_type in ["unit", "all"]:
            test_files.extend([
                "tests/test_data.py",
                "tests/test_models.py",
                "tests/test_inference.py"
            ])
        
        if args.test_type in ["api", "all"]:
            test_files.append("tests/test_api.py")
        
        if args.test_type in ["integration", "all"]:
            # Add integration tests if they exist
            integration_tests = Path("tests/test_integration.py")
            if integration_tests.exists():
                test_files.append(str(integration_tests))
        
        # Run tests
        success_count = 0
        total_tests = len(test_files)
        
        for test_file in test_files:
            if Path(test_file).exists():
                command = " ".join(pytest_args + [test_file])
                success = run_command(command, f"Running {test_file}")
                if success:
                    success_count += 1
            else:
                print(f"⚠️  Test file not found: {test_file}")
        
        # Run linting if requested
        if args.test_type == "all":
            print(f"\n{'='*60}")
            print("🔍 Running Code Quality Checks")
            print(f"{'='*60}")
            
            # Check if flake8 is available
            try:
                import flake8
                lint_command = "python -m flake8 src/ --max-line-length=100 --ignore=E203,W503"
                run_command(lint_command, "Code linting with flake8")
            except ImportError:
                print("⚠️  flake8 not found, skipping linting")
        
        # Summary
        print(f"\n{'='*60}")
        print("📊 TEST SUMMARY")
        print(f"{'='*60}")
        print(f"✅ Passed: {success_count}/{total_tests}")
        print(f"❌ Failed: {total_tests - success_count}/{total_tests}")
        
        if success_count == total_tests:
            print("🎉 All tests passed!")
            
            if args.coverage:
                print("\n📈 Coverage report generated in htmlcov/index.html")
            
            print("\n🚀 Next steps:")
            print("1. Train models: python scripts/train_model.py --data-dir data/raw/sample_foods")
            print("2. Start API: python scripts/run_api.py")
            print("3. Launch app: streamlit run app.py")
            
            return 0
        else:
            print("💥 Some tests failed. Please check the output above.")
            return 1
    
    except Exception as e:
        print(f"❌ Test runner error: {e}")
        return 1
    
    finally:
        # Restore original working directory
        os.chdir(original_cwd)


if __name__ == "__main__":
    exit(main())
