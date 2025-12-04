"""
Main Experiment Runner

Runs synthetic data generation and evaluation experiments.

Usage:
    python experiments/run_experiment.py --config experiments/configs/group_based_10feat.yaml
    python experiments/run_experiment.py --quick-test
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
from loguru import logger

# Configure logging
logger.add(
    project_root / "results/logs/experiment_{time}.log",
    rotation="100 MB",
    level="INFO"
)


def load_config(config_path: Path) -> dict:
    """Load experiment configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_quick_test():
    """Run a quick test with demo data."""
    logger.info("Running quick test with MIMIC-IV demo data...")
    
    from src.data.mimic_demo_loader import MIMICDemoLoader
    from src.data.preprocessing import DataPreprocessor, prepare_data_splits
    from src.data.feature_selection import FeatureSelector
    from src.evaluation.fidelity import FidelityEvaluator
    from src.evaluation.utility import UtilityEvaluator
    
    # Load MIMIC-IV demo data (downloads automatically if needed)
    loader = MIMICDemoLoader()
    df = loader.load()
    
    logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
    
    # Preprocess
    preprocessor = DataPreprocessor(handle_missing="median", normalize=False)
    df_processed = preprocessor.fit_transform(df)
    
    # Select features
    selector = FeatureSelector()
    df_10 = selector.select_features(df_processed, n_features=10)
    
    logger.info(f"Selected features: {list(df_10.columns)}")
    
    # Split data
    train_df, test_df = prepare_data_splits(df_10)
    
    # For quick test, use real data as "synthetic" (to test pipeline)
    synthetic_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Evaluate fidelity
    fidelity_eval = FidelityEvaluator()
    fidelity_results = fidelity_eval.evaluate(train_df, synthetic_df)
    
    logger.info(f"Fidelity - Mean KL: {fidelity_results['summary']['mean_kl_divergence']:.4f}")
    
    # Evaluate utility
    utility_eval = UtilityEvaluator()
    utility_results = utility_eval.evaluate(train_df, test_df, synthetic_df)
    
    logger.info(f"Utility - TSTR AUC: {utility_results['tstr']['auc']:.4f}")
    logger.info(f"Utility - TRTR AUC: {utility_results['trtr']['auc']:.4f}")
    
    logger.info("Quick test completed successfully!")
    
    return {
        "fidelity": fidelity_results,
        "utility": utility_results,
    }


def run_experiment(config: dict):
    """Run a full experiment based on configuration."""
    logger.info(f"Running experiment: {config.get('name', 'unnamed')}")
    
    # TODO: Implement full experiment pipeline
    # 1. Load and preprocess data
    # 2. Initialize LLM client
    # 3. Generate synthetic data
    # 4. Evaluate results
    # 5. Save outputs
    
    raise NotImplementedError(
        "Full experiment pipeline not yet implemented. "
        "Use --quick-test for now."
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run synthetic EHR generation experiments"
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to experiment configuration file"
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Run a quick test with demo data"
    )
    
    args = parser.parse_args()
    
    if args.quick_test:
        results = run_quick_test()
        
        # Save results
        output_path = project_root / "results" / "quick_test_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy types for JSON serialization
        def convert(obj):
            import numpy as np
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        
        with open(output_path, "w") as f:
            json.dump(convert(results), f, indent=2)
        
        logger.info(f"Results saved to {output_path}")
        
    elif args.config:
        if not args.config.exists():
            logger.error(f"Config file not found: {args.config}")
            sys.exit(1)
        
        config = load_config(args.config)
        run_experiment(config)
        
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

