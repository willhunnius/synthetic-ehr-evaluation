"""
Simple Synthetic Data Generation Test

Generates 50 synthetic patients using the MIMIC-IV demo data
and evaluates the results.

Estimated:
- Time: 2-3 minutes
- Cost: ~$0.50-1.00 (GPT-4 Turbo)

Usage:
    python scripts/run_simple_generation.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import json
import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger

# Configure logging
logger.add(
    project_root / "results/logs/generation_{time}.log",
    rotation="10 MB",
    level="INFO"
)


def main():
    print("=" * 60)
    print(" Synthetic EHR Generation - Simple Test")
    print(" Using MIMIC-IV Demo Data + GPT-4")
    print("=" * 60)
    print()
    
    # =========================================================================
    # Step 1: Load Real Data
    # =========================================================================
    print("📊 Step 1: Loading MIMIC-IV demo data...")
    
    from src.data.mimic_demo_loader import MIMICDemoLoader
    from src.data.preprocessing import DataPreprocessor, prepare_data_splits
    
    loader = MIMICDemoLoader()
    df_raw = loader.load()
    
    print(f"   Loaded {len(df_raw)} ICU stays")
    print(f"   Features: {len(df_raw.columns)}")
    print(f"   Mortality rate: {df_raw['actualhospitalmortality'].mean():.1%}")
    print()
    
    # =========================================================================
    # Step 2: Select Features (10-feature subset)
    # =========================================================================
    print("🔧 Step 2: Selecting 10-feature subset...")
    
    # Select key features that exist in the demo data
    target_features = [
        "age",
        "gender", 
        "heart_rate_mean",
        "sbp_mean",
        "respiratory_rate_mean",
        "glucose_mean",
        "creatinine_mean",
        "hemoglobin_mean",
        "wbc_mean",
        "actualhospitalmortality",
    ]
    
    # Filter to available features
    available_features = [f for f in target_features if f in df_raw.columns]
    print(f"   Available features: {available_features}")
    
    df = df_raw[available_features].copy()
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].median())
    
    print(f"   Final shape: {df.shape}")
    print()
    
    # =========================================================================
    # Step 3: Split Data
    # =========================================================================
    print("✂️  Step 3: Splitting train/test...")
    
    train_df, test_df = prepare_data_splits(
        df, 
        target_column="actualhospitalmortality",
        test_size=0.2,
        random_state=42
    )
    
    print(f"   Train: {len(train_df)} samples")
    print(f"   Test: {len(test_df)} samples")
    print()
    
    # =========================================================================
    # Step 4: Compute Feature Statistics (for prompting)
    # =========================================================================
    print("📈 Step 4: Computing feature statistics...")
    
    from src.data.feature_selection import FeatureSelector
    
    selector = FeatureSelector()
    feature_schema = selector.get_feature_schema(train_df)
    
    print("   Feature statistics computed for prompting")
    print()
    
    # =========================================================================
    # Step 5: Initialize Generator
    # =========================================================================
    print("🤖 Step 5: Initializing GPT-4 generator...")
    
    from src.generation.group_generator import GroupBasedGenerator
    from src.utils.llm_client import OpenAIClient
    
    # Initialize LLM client
    # Options: "gpt-4o-mini" (cheapest), "gpt-4o", "gpt-3.5-turbo", "gpt-4-turbo"
    llm_client = OpenAIClient(
        model="gpt-4o-mini",  # Cheapest and most accessible model
        requests_per_minute=30,
    )
    
    # Initialize generator
    generator = GroupBasedGenerator(
        llm_client=llm_client,
        temperature=0.7,
        max_tokens=4096,
    )
    generator.set_feature_schema(feature_schema)
    
    print("   Generator ready!")
    print()
    
    # =========================================================================
    # Step 6: Generate Synthetic Data
    # =========================================================================
    n_synthetic = 50  # Generate 50 samples for quick test
    
    print(f"🔮 Step 6: Generating {n_synthetic} synthetic patients...")
    print("   (This will make API calls to OpenAI - ~$0.50-1.00)")
    print()
    
    # Ask for confirmation
    response = input("   Continue? [y/N]: ").strip().lower()
    if response != 'y':
        print("   Cancelled.")
        return
    
    print()
    print("   Generating (this takes 1-2 minutes)...")
    
    start_time = datetime.now()
    
    synthetic_df = generator.generate(
        n_samples=n_synthetic,
        features=available_features,
        real_data=train_df,
        grouping_cols=["gender"],  # Group by gender
        batch_size=25,  # 25 samples per API call
    )
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print(f"   ✓ Generated {len(synthetic_df)} synthetic records in {duration:.1f}s")
    print()
    
    # =========================================================================
    # Step 7: Evaluate Results
    # =========================================================================
    print("📊 Step 7: Evaluating synthetic data quality...")
    print()
    
    from src.evaluation.fidelity import FidelityEvaluator
    from src.evaluation.utility import UtilityEvaluator
    
    # Remove group column for evaluation
    if "_group" in synthetic_df.columns:
        synthetic_eval = synthetic_df.drop(columns=["_group"])
    else:
        synthetic_eval = synthetic_df
    
    # Fidelity evaluation
    print("   📐 Fidelity (distribution matching)...")
    fidelity_eval = FidelityEvaluator()
    fidelity_results = fidelity_eval.evaluate(train_df, synthetic_eval)
    
    print(f"      Mean KL Divergence: {fidelity_results['summary']['mean_kl_divergence']:.4f}")
    print(f"      Max KL Divergence: {fidelity_results['summary']['max_kl_divergence']:.4f}")
    print()
    
    # Utility evaluation (train on synthetic, test on real)
    print("   🎯 Utility (mortality prediction)...")
    utility_eval = UtilityEvaluator()
    
    # TSTR: Train-Synthetic, Test-Real
    tstr_results = utility_eval.evaluate_tstr(synthetic_eval, test_df)
    
    # TRTR: Train-Real, Test-Real (baseline)
    trtr_results = utility_eval.evaluate_trtr(train_df, test_df)
    
    print(f"      TSTR AUC (synthetic→real): {tstr_results['auc']:.4f}")
    print(f"      TRTR AUC (real→real):      {trtr_results['auc']:.4f}")
    print(f"      Utility Gap:               {trtr_results['auc'] - tstr_results['auc']:.4f}")
    print()
    
    # =========================================================================
    # Step 8: Save Results
    # =========================================================================
    print("💾 Step 8: Saving results...")
    
    # Save synthetic data
    output_dir = project_root / "results"
    output_dir.mkdir(exist_ok=True)
    
    synthetic_df.to_csv(output_dir / "synthetic_test_50samples.csv", index=False)
    
    # Save evaluation results
    results = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "n_samples": n_synthetic,
            "n_features": len(available_features),
            "strategy": "group_based",
            "model": "gpt-4o-mini",
        },
        "fidelity": {
            "mean_kl": fidelity_results['summary']['mean_kl_divergence'],
            "max_kl": fidelity_results['summary']['max_kl_divergence'],
        },
        "utility": {
            "tstr_auc": tstr_results['auc'],
            "trtr_auc": trtr_results['auc'],
            "gap": trtr_results['auc'] - tstr_results['auc'],
        },
        "duration_seconds": duration,
    }
    
    with open(output_dir / "simple_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"   ✓ Synthetic data: results/synthetic_test_50samples.csv")
    print(f"   ✓ Results: results/simple_test_results.json")
    print()
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("=" * 60)
    print(" ✅ EXPERIMENT COMPLETE!")
    print("=" * 60)
    print()
    print(" Results Summary:")
    print(" ─────────────────────────────────────────────────")
    print(f" Synthetic samples generated: {len(synthetic_df)}")
    print(f" Generation time:            {duration:.1f} seconds")
    print(f" Mean KL Divergence:         {fidelity_results['summary']['mean_kl_divergence']:.4f}")
    print(f" TSTR AUC:                   {tstr_results['auc']:.4f}")
    print(f" TRTR AUC (baseline):        {trtr_results['auc']:.4f}")
    print(" ─────────────────────────────────────────────────")
    print()
    
    # Interpretation
    if tstr_results['auc'] > 0.7:
        print(" 🎉 Great result! Synthetic data maintains good utility.")
    elif tstr_results['auc'] > 0.6:
        print(" 👍 Decent result. Synthetic data has some utility.")
    else:
        print(" ⚠️  Poor result. Synthetic data may not be useful.")
    
    print()
    print(" Next steps:")
    print("   1. Check results/synthetic_test_50samples.csv")
    print("   2. Run with more samples: change n_synthetic = 1000")
    print("   3. Try 83 features to test the 'curse of dimensionality'")
    print()


if __name__ == "__main__":
    main()

