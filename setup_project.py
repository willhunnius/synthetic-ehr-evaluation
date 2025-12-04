"""
Project Setup Script

Creates the complete directory structure and placeholder files.

Usage:
    python setup_project.py
"""

import os
from pathlib import Path


def create_directory_structure():
    """Create all required directories."""
    
    project_root = Path(__file__).parent
    
    directories = [
        # Config
        "config",
        "config/prompts",
        
        # Data
        "data",
        "data/raw",
        "data/raw/eicu",
        "data/processed",
        "data/synthetic",
        
        # Documentation
        "docs",
        
        # Source code
        "src",
        "src/data",
        "src/generation",
        "src/evaluation",
        "src/utils",
        
        # Experiments
        "experiments",
        "experiments/configs",
        
        # Results
        "results",
        "results/figures",
        "results/tables",
        "results/logs",
        
        # Notebooks
        "notebooks",
        
        # Tests
        "tests",
        
        # PyHealth contribution
        "pyhealth_contribution",
    ]
    
    print("Creating directory structure...")
    for dir_path in directories:
        full_path = project_root / dir_path
        full_path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {dir_path}/")
    
    # Create .gitkeep files
    gitkeep_dirs = [
        "data/raw",
        "data/processed",
        "data/synthetic",
        "results/figures",
        "results/tables",
        "results/logs",
    ]
    
    print("\nCreating .gitkeep files...")
    for dir_path in gitkeep_dirs:
        gitkeep = project_root / dir_path / ".gitkeep"
        gitkeep.touch()
        print(f"  ✓ {dir_path}/.gitkeep")


def create_init_files():
    """Create __init__.py files."""
    
    project_root = Path(__file__).parent
    
    init_locations = [
        "src/__init__.py",
        "src/data/__init__.py",
        "src/generation/__init__.py",
        "src/evaluation/__init__.py",
        "src/utils/__init__.py",
        "tests/__init__.py",
    ]
    
    print("\nChecking __init__.py files...")
    for init_path in init_locations:
        full_path = project_root / init_path
        if not full_path.exists():
            full_path.touch()
            print(f"  ✓ Created {init_path}")
        else:
            print(f"  ○ {init_path} already exists")


def create_notebook_templates():
    """Create Jupyter notebook templates."""
    
    project_root = Path(__file__).parent
    
    notebooks = {
        "01_data_exploration.ipynb": {
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": ["# Data Exploration\\n", "\\n", "Explore the eICU dataset."]
                },
                {
                    "cell_type": "code",
                    "source": [
                        "import sys\\n",
                        "sys.path.append('..')\\n",
                        "\\n",
                        "import pandas as pd\\n",
                        "import numpy as np\\n",
                        "import matplotlib.pyplot as plt\\n",
                        "import seaborn as sns\\n",
                        "\\n",
                        "from src.data.loader import EICUDataLoader"
                    ]
                },
                {
                    "cell_type": "code",
                    "source": [
                        "# Load data (use demo if real data not available)\\n",
                        "loader = EICUDataLoader('../data/raw/eicu')\\n",
                        "df = loader.get_demo_data(n_samples=1000)\\n",
                        "print(f'Loaded {len(df)} samples with {len(df.columns)} features')\\n",
                        "df.head()"
                    ]
                }
            ]
        },
        "02_data_preprocessing.ipynb": {
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": ["# Data Preprocessing\\n", "\\n", "Preprocess and prepare data for generation."]
                },
                {
                    "cell_type": "code",
                    "source": [
                        "import sys\\n",
                        "sys.path.append('..')\\n",
                        "\\n",
                        "from src.data.preprocessing import DataPreprocessor\\n",
                        "from src.data.feature_selection import FeatureSelector"
                    ]
                }
            ]
        },
        "03_synthetic_generation.ipynb": {
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": ["# Synthetic Data Generation\\n", "\\n", "Generate synthetic EHR data using LLMs."]
                },
                {
                    "cell_type": "code",
                    "source": [
                        "import sys\\n",
                        "sys.path.append('..')\\n",
                        "\\n",
                        "from src.utils.llm_client import OpenAIClient\\n",
                        "# from src.generation.group_generator import GroupBasedGenerator"
                    ]
                }
            ]
        },
        "04_evaluation.ipynb": {
            "cells": [
                {
                    "cell_type": "markdown",
                    "source": ["# Evaluation\\n", "\\n", "Evaluate synthetic data quality."]
                },
                {
                    "cell_type": "code",
                    "source": [
                        "import sys\\n",
                        "sys.path.append('..')\\n",
                        "\\n",
                        "from src.evaluation.fidelity import FidelityEvaluator\\n",
                        "from src.evaluation.utility import UtilityEvaluator"
                    ]
                }
            ]
        }
    }
    
    import json
    
    print("\nCreating notebook templates...")
    for name, content in notebooks.items():
        notebook_path = project_root / "notebooks" / name
        
        if notebook_path.exists():
            print(f"  ○ {name} already exists")
            continue
        
        notebook = {
            "cells": [],
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "name": "python",
                    "version": "3.10.0"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 4
        }
        
        for cell_def in content["cells"]:
            cell = {
                "cell_type": cell_def["cell_type"],
                "metadata": {},
                "source": cell_def["source"]
            }
            if cell_def["cell_type"] == "code":
                cell["execution_count"] = None
                cell["outputs"] = []
            notebook["cells"].append(cell)
        
        with open(notebook_path, "w") as f:
            json.dump(notebook, f, indent=2)
        
        print(f"  ✓ Created {name}")


def main():
    """Run setup."""
    print("=" * 60)
    print(" DL4H Final Project - Setup")
    print("=" * 60)
    
    create_directory_structure()
    create_init_files()
    create_notebook_templates()
    
    print("\n" + "=" * 60)
    print(" Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run: pip install -r requirements.txt")
    print("  2. Copy .env.example to .env and add your API keys")
    print("  3. Run: python verify_setup.py")
    print("  4. See docs/DATA_ACCESS.md for data access instructions")


if __name__ == "__main__":
    main()

