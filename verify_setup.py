"""
Setup Verification Script

Run this script to verify your environment is correctly configured.

Usage:
    python verify_setup.py
"""

import sys
from pathlib import Path


def print_header(text: str) -> None:
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f" {text}")
    print("=" * 60)


def print_result(name: str, success: bool, message: str = "") -> None:
    """Print a result line."""
    status = "✓" if success else "✗"
    msg = f" - {message}" if message else ""
    print(f"  {status} {name}{msg}")


def check_python_version() -> bool:
    """Check Python version."""
    print_header("Python Version")
    version = sys.version_info
    success = version >= (3, 9)
    print_result(
        f"Python {version.major}.{version.minor}.{version.micro}",
        success,
        "Required: 3.9+" if not success else ""
    )
    return success


def check_packages() -> bool:
    """Check required packages."""
    print_header("Required Packages")
    
    packages = {
        "numpy": "Core numerical computing",
        "pandas": "Data manipulation",
        "scipy": "Scientific computing",
        "sklearn": "Machine learning (scikit-learn)",
        "xgboost": "Gradient boosting for mortality prediction",
        "openai": "OpenAI API client",
        "langchain": "LLM framework",
        "matplotlib": "Plotting",
        "seaborn": "Statistical visualization",
        "tqdm": "Progress bars",
        "loguru": "Logging",
        "yaml": "Configuration (PyYAML)",
        "dotenv": "Environment variables (python-dotenv)",
    }
    
    all_success = True
    for pkg, description in packages.items():
        try:
            if pkg == "sklearn":
                import sklearn
            elif pkg == "yaml":
                import yaml
            elif pkg == "dotenv":
                import dotenv
            else:
                __import__(pkg)
            print_result(pkg, True, description)
        except ImportError:
            print_result(pkg, False, f"NOT INSTALLED - {description}")
            all_success = False
    
    return all_success


def check_optional_packages() -> None:
    """Check optional packages."""
    print_header("Optional Packages")
    
    optional = {
        "anthropic": "Claude API",
        "google.generativeai": "Gemini API",
        "pyhealth": "PyHealth library",
    }
    
    for pkg, description in optional.items():
        try:
            __import__(pkg)
            print_result(pkg, True, description)
        except ImportError:
            print(f"  ○ {pkg} - {description} (optional)")


def check_api_keys() -> bool:
    """Check API key configuration."""
    print_header("API Keys")
    
    import os
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        print("  ⚠ python-dotenv not installed, checking environment only")
    
    keys = {
        "OPENAI_API_KEY": ("OpenAI", True),
        "ANTHROPIC_API_KEY": ("Anthropic/Claude", False),
        "GOOGLE_API_KEY": ("Google/Gemini", False),
    }
    
    all_required = True
    for key, (name, required) in keys.items():
        value = os.getenv(key)
        if value:
            # Mask the key
            masked = value[:8] + "..." + value[-4:] if len(value) > 12 else "***"
            print_result(key, True, f"{name} configured: {masked}")
        elif required:
            print_result(key, False, f"{name} - REQUIRED but not set!")
            all_required = False
        else:
            print(f"  ○ {key} - {name} (optional)")
    
    return all_required


def check_directory_structure() -> bool:
    """Check project directory structure."""
    print_header("Directory Structure")
    
    project_root = Path(__file__).parent
    
    required_dirs = [
        "config",
        "config/prompts",
        "data",
        "docs",
        "src",
        "src/data",
        "src/generation",
        "src/evaluation",
        "src/utils",
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        exists = full_path.exists()
        if not exists:
            all_exist = False
        print_result(dir_path, exists, "" if exists else "MISSING")
    
    return all_exist


def check_config_files() -> bool:
    """Check configuration files."""
    print_header("Configuration Files")
    
    project_root = Path(__file__).parent
    
    config_files = [
        ("config/config.yaml", True),
        ("requirements.txt", True),
        (".env", False),
        ("config/prompts/group_based.txt", True),
    ]
    
    all_required = True
    for file_path, required in config_files:
        full_path = project_root / file_path
        exists = full_path.exists()
        
        if exists:
            print_result(file_path, True)
        elif required:
            print_result(file_path, False, "REQUIRED")
            all_required = False
        else:
            print(f"  ○ {file_path} (optional)")
    
    return all_required


def check_src_modules() -> bool:
    """Check source modules are importable."""
    print_header("Source Modules")
    
    # Add src to path
    project_root = Path(__file__).parent
    sys.path.insert(0, str(project_root))
    
    modules = [
        "src",
        "src.data",
        "src.generation",
        "src.evaluation",
        "src.utils",
    ]
    
    all_success = True
    for module in modules:
        try:
            __import__(module)
            print_result(module, True)
        except Exception as e:
            print_result(module, False, str(e)[:50])
            all_success = False
    
    return all_success


def main():
    """Run all verification checks."""
    print("\n" + "=" * 60)
    print(" DL4H Final Project - Setup Verification")
    print(" Synthetic EHR Generation with Commercial LLMs")
    print("=" * 60)
    
    results = {
        "Python Version": check_python_version(),
        "Required Packages": check_packages(),
        "Directory Structure": check_directory_structure(),
        "Config Files": check_config_files(),
        "Source Modules": check_src_modules(),
        "API Keys": check_api_keys(),
    }
    
    check_optional_packages()
    
    # Summary
    print_header("Summary")
    all_passed = True
    for check, passed in results.items():
        print_result(check, passed)
        if not passed:
            all_passed = False
    
    print()
    if all_passed:
        print("✓ All checks passed! Your environment is ready.")
        print("\nNext steps:")
        print("  1. Obtain data access (see docs/DATA_ACCESS.md)")
        print("  2. Run: python -m src.data.loader (to test data loading)")
        print("  3. Open notebooks/01_data_exploration.ipynb")
    else:
        print("✗ Some checks failed. Please address the issues above.")
        print("\nFor help:")
        print("  - See docs/SETUP.md for detailed setup instructions")
        print("  - Run: pip install -r requirements.txt")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

