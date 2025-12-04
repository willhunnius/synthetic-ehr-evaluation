"""
Download MIMIC-IV Demo Dataset

This script downloads the freely available MIMIC-IV demo dataset
for testing code while waiting for full data access.

Usage:
    python scripts/download_demo_data.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.mimic_demo_loader import MIMICDemoLoader


def main():
    print("=" * 60)
    print(" MIMIC-IV Demo Dataset Downloader")
    print(" For testing code while awaiting full data access")
    print("=" * 60)
    print()
    print("Dataset: https://physionet.org/content/mimic-iv-demo/2.2/")
    print("- 100 patients")
    print("- No credentialing required")
    print("- Perfect for code testing")
    print()
    
    # Initialize loader
    loader = MIMICDemoLoader()
    
    print(f"Download directory: {loader.data_dir}")
    print()
    
    # Download
    print("Downloading files...")
    loader.download()
    
    print()
    print("=" * 60)
    print(" Loading and validating data...")
    print("=" * 60)
    
    # Load and show summary
    df = loader.load()
    
    print()
    print("Dataset Summary:")
    print("-" * 40)
    print(f"  Total ICU stays: {len(df)}")
    print(f"  Total features: {len(df.columns)}")
    print(f"  Mortality rate: {df['actualhospitalmortality'].mean():.2%}")
    print()
    print("Available features:")
    for i, col in enumerate(df.columns):
        print(f"  {i+1:2}. {col}")
    
    print()
    print("=" * 60)
    print(" Download complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Run: python experiments/run_experiment.py --quick-test")
    print("  2. Open: notebooks/01_data_exploration.ipynb")
    print()
    
    # Save processed data
    output_path = project_root / "data" / "processed" / "mimic_demo_processed.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed data saved to: {output_path}")


if __name__ == "__main__":
    main()

