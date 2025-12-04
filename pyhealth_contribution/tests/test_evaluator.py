"""
Unit tests for Synthetic EHR Evaluator

Run with: pytest tests/test_evaluator.py -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from synthetic_ehr_evaluation_example import SyntheticDataEvaluator


@pytest.fixture
def sample_real_data():
    """Generate sample real data for testing."""
    np.random.seed(42)
    n = 500
    data = pd.DataFrame({
        "age": np.random.normal(65, 15, n).clip(18, 100),
        "gender": np.random.choice(["M", "F"], n),
        "heart_rate": np.random.normal(80, 15, n),
        "glucose": np.random.normal(120, 40, n),
        "mortality": np.random.choice([0, 1], n, p=[0.85, 0.15]),
    })
    return data


@pytest.fixture
def sample_synthetic_data():
    """Generate sample synthetic data for testing."""
    np.random.seed(123)
    n = 500
    data = pd.DataFrame({
        "age": np.random.normal(63, 14, n).clip(18, 100),
        "gender": np.random.choice(["M", "F"], n),
        "heart_rate": np.random.normal(82, 16, n),
        "glucose": np.random.normal(125, 42, n),
        "mortality": np.random.choice([0, 1], n, p=[0.83, 0.17]),
    })
    return data


@pytest.fixture
def evaluator():
    """Create evaluator instance."""
    return SyntheticDataEvaluator(target_column="mortality")


class TestKLDivergence:
    """Tests for KL divergence calculation."""
    
    def test_identical_distributions(self, evaluator):
        """KL divergence should be near zero for identical distributions."""
        data = np.random.normal(0, 1, 1000)
        kl = evaluator.compute_kl_divergence(data, data)
        assert kl < 0.01, f"KL divergence for identical data should be ~0, got {kl}"
    
    def test_different_distributions(self, evaluator):
        """KL divergence should be positive for different distributions."""
        real = np.random.normal(0, 1, 1000)
        synthetic = np.random.normal(5, 1, 1000)  # Shifted mean
        kl = evaluator.compute_kl_divergence(real, synthetic)
        assert kl > 0.5, f"KL divergence for different distributions should be large, got {kl}"
    
    def test_handles_empty_arrays(self, evaluator):
        """Should handle empty arrays gracefully."""
        kl = evaluator.compute_kl_divergence(np.array([]), np.array([1, 2, 3]))
        assert kl == float("inf")
    
    def test_handles_nan_values(self, evaluator):
        """Should handle NaN values."""
        real = np.array([1, 2, np.nan, 4, 5])
        synthetic = np.array([1.1, 2.1, 3.1, 4.1, 5.1])
        kl = evaluator.compute_kl_divergence(real, synthetic)
        assert np.isfinite(kl), "KL divergence should be finite after removing NaNs"


class TestFidelityEvaluation:
    """Tests for fidelity evaluation."""
    
    def test_returns_expected_keys(self, evaluator, sample_real_data, sample_synthetic_data):
        """Fidelity results should contain expected keys."""
        results = evaluator.evaluate_fidelity(sample_real_data, sample_synthetic_data)
        assert "per_feature" in results
        assert "mean_kl" in results
        assert "max_kl" in results
    
    def test_evaluates_all_numerical_columns(self, evaluator, sample_real_data, sample_synthetic_data):
        """Should evaluate all numerical columns."""
        results = evaluator.evaluate_fidelity(sample_real_data, sample_synthetic_data)
        numerical_cols = sample_real_data.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            assert col in results["per_feature"], f"Missing fidelity score for {col}"


class TestUtilityEvaluation:
    """Tests for utility (TSTR) evaluation."""
    
    def test_returns_expected_keys(self, evaluator, sample_real_data, sample_synthetic_data):
        """Utility results should contain expected keys."""
        from sklearn.model_selection import train_test_split
        
        real_train, real_test = train_test_split(
            sample_real_data, test_size=0.2, random_state=42
        )
        results = evaluator.evaluate_utility(real_train, real_test, sample_synthetic_data)
        
        assert "tstr_auc" in results
        assert "trtr_auc" in results
        assert "utility_gap" in results
    
    def test_auc_in_valid_range(self, evaluator, sample_real_data, sample_synthetic_data):
        """AUC values should be between 0 and 1."""
        from sklearn.model_selection import train_test_split
        
        real_train, real_test = train_test_split(
            sample_real_data, test_size=0.2, random_state=42
        )
        results = evaluator.evaluate_utility(real_train, real_test, sample_synthetic_data)
        
        assert 0 <= results["tstr_auc"] <= 1, f"TSTR AUC out of range: {results['tstr_auc']}"
        assert 0 <= results["trtr_auc"] <= 1, f"TRTR AUC out of range: {results['trtr_auc']}"


class TestPrivacyEvaluation:
    """Tests for privacy evaluation."""
    
    def test_returns_expected_keys(self, evaluator, sample_real_data, sample_synthetic_data):
        """Privacy results should contain expected keys."""
        from sklearn.model_selection import train_test_split
        
        real_train, real_test = train_test_split(
            sample_real_data, test_size=0.2, random_state=42
        )
        results = evaluator.evaluate_privacy(real_train, real_test, sample_synthetic_data)
        
        assert "mia_auc" in results
        assert "privacy_score" in results
        assert "risk_level" in results
    
    def test_privacy_score_in_valid_range(self, evaluator, sample_real_data, sample_synthetic_data):
        """Privacy score should be between 0 and 1."""
        from sklearn.model_selection import train_test_split
        
        real_train, real_test = train_test_split(
            sample_real_data, test_size=0.2, random_state=42
        )
        results = evaluator.evaluate_privacy(real_train, real_test, sample_synthetic_data)
        
        assert 0 <= results["privacy_score"] <= 1, f"Privacy score out of range: {results['privacy_score']}"


class TestFullEvaluation:
    """Tests for complete evaluation pipeline."""
    
    def test_evaluate_returns_all_metrics(self, evaluator, sample_real_data, sample_synthetic_data):
        """Full evaluation should return all metric categories."""
        results = evaluator.evaluate(sample_real_data, sample_synthetic_data)
        
        assert "fidelity" in results
        assert "utility" in results
        assert "privacy" in results
        assert "summary" in results
    
    def test_summary_contains_key_metrics(self, evaluator, sample_real_data, sample_synthetic_data):
        """Summary should contain key metrics."""
        results = evaluator.evaluate(sample_real_data, sample_synthetic_data)
        
        summary = results["summary"]
        assert "mean_kl_divergence" in summary
        assert "tstr_auc" in summary
        assert "utility_gap" in summary
        assert "privacy_score" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

