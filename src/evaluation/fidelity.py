"""
Fidelity Evaluation Module

Measures how well synthetic data matches real data distributions.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import entropy, ks_2samp, wasserstein_distance
from loguru import logger


def compute_kl_divergence(
    real_data: Union[np.ndarray, pd.Series],
    synthetic_data: Union[np.ndarray, pd.Series],
    n_bins: int = 50,
    epsilon: float = 1e-10,
) -> float:
    """
    Compute KL divergence between real and synthetic distributions.
    
    KL(P || Q) = Σ P(x) * log(P(x) / Q(x))
    
    Args:
        real_data: Real data values
        synthetic_data: Synthetic data values
        n_bins: Number of histogram bins
        epsilon: Small value to avoid log(0)
        
    Returns:
        KL divergence score
    """
    # Convert to numpy arrays
    real = np.asarray(real_data).flatten()
    synthetic = np.asarray(synthetic_data).flatten()
    
    # Remove NaN values
    real = real[~np.isnan(real)]
    synthetic = synthetic[~np.isnan(synthetic)]
    
    if len(real) == 0 or len(synthetic) == 0:
        return float("inf")
    
    # Determine bin edges from combined data
    combined = np.concatenate([real, synthetic])
    bin_edges = np.histogram_bin_edges(combined, bins=n_bins)
    
    # Compute histograms
    real_hist, _ = np.histogram(real, bins=bin_edges, density=True)
    synthetic_hist, _ = np.histogram(synthetic, bins=bin_edges, density=True)
    
    # Add epsilon and normalize
    real_hist = real_hist + epsilon
    synthetic_hist = synthetic_hist + epsilon
    
    real_hist = real_hist / real_hist.sum()
    synthetic_hist = synthetic_hist / synthetic_hist.sum()
    
    # Compute KL divergence
    kl_div = entropy(real_hist, synthetic_hist)
    
    return float(kl_div)


def compute_js_divergence(
    real_data: Union[np.ndarray, pd.Series],
    synthetic_data: Union[np.ndarray, pd.Series],
    n_bins: int = 50,
) -> float:
    """
    Compute Jensen-Shannon divergence (symmetric version of KL).
    
    JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    where M = 0.5 * (P + Q)
    
    Args:
        real_data: Real data values
        synthetic_data: Synthetic data values
        n_bins: Number of histogram bins
        
    Returns:
        JS divergence score (bounded [0, 1])
    """
    real = np.asarray(real_data).flatten()
    synthetic = np.asarray(synthetic_data).flatten()
    
    real = real[~np.isnan(real)]
    synthetic = synthetic[~np.isnan(synthetic)]
    
    if len(real) == 0 or len(synthetic) == 0:
        return 1.0
    
    combined = np.concatenate([real, synthetic])
    bin_edges = np.histogram_bin_edges(combined, bins=n_bins)
    
    real_hist, _ = np.histogram(real, bins=bin_edges, density=True)
    synthetic_hist, _ = np.histogram(synthetic, bins=bin_edges, density=True)
    
    # Normalize
    real_hist = real_hist / real_hist.sum() if real_hist.sum() > 0 else real_hist
    synthetic_hist = synthetic_hist / synthetic_hist.sum() if synthetic_hist.sum() > 0 else synthetic_hist
    
    # Compute midpoint distribution
    m = 0.5 * (real_hist + synthetic_hist)
    
    # Compute JS divergence
    js_div = 0.5 * entropy(real_hist, m) + 0.5 * entropy(synthetic_hist, m)
    
    return float(js_div)


class FidelityEvaluator:
    """
    Comprehensive fidelity evaluation for synthetic data.
    
    Metrics:
        - KL Divergence: Measures distribution match
        - JS Divergence: Symmetric version of KL
        - Wasserstein Distance: Earth mover's distance
        - KS Statistic: Kolmogorov-Smirnov test
        - Correlation Difference: Feature correlation preservation
    """
    
    def __init__(
        self,
        n_bins: int = 50,
        numerical_features: Optional[List[str]] = None,
        categorical_features: Optional[List[str]] = None,
    ):
        """
        Initialize the fidelity evaluator.
        
        Args:
            n_bins: Number of bins for histogram-based metrics
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
        """
        self.n_bins = n_bins
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self._results: Dict[str, Dict] = {}
    
    def _detect_feature_types(
        self,
        df: pd.DataFrame,
    ) -> Tuple[List[str], List[str]]:
        """Automatically detect numerical and categorical features."""
        numerical = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical = df.select_dtypes(include=["object", "category"]).columns.tolist()
        return numerical, categorical
    
    def compute_marginal_fidelity(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute marginal distribution fidelity for each feature.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            features: Features to evaluate (None for all)
            
        Returns:
            Dictionary of feature -> metrics
        """
        if features is None:
            numerical, categorical = self._detect_feature_types(real_data)
            features = numerical + categorical
        
        results = {}
        
        for feature in features:
            if feature not in real_data.columns or feature not in synthetic_data.columns:
                continue
            
            real_vals = real_data[feature]
            syn_vals = synthetic_data[feature]
            
            # Check if numerical
            if real_vals.dtype in [np.float64, np.int64, float, int]:
                results[feature] = {
                    "kl_divergence": compute_kl_divergence(real_vals, syn_vals, self.n_bins),
                    "js_divergence": compute_js_divergence(real_vals, syn_vals, self.n_bins),
                    "wasserstein": wasserstein_distance(
                        real_vals.dropna(),
                        syn_vals.dropna()
                    ) if len(syn_vals.dropna()) > 0 else float("inf"),
                    "ks_statistic": ks_2samp(
                        real_vals.dropna(),
                        syn_vals.dropna()
                    )[0] if len(syn_vals.dropna()) > 0 else 1.0,
                }
            else:
                # Categorical feature
                real_dist = real_vals.value_counts(normalize=True)
                syn_dist = syn_vals.value_counts(normalize=True)
                
                # Align categories
                all_cats = set(real_dist.index) | set(syn_dist.index)
                real_probs = np.array([real_dist.get(c, 1e-10) for c in all_cats])
                syn_probs = np.array([syn_dist.get(c, 1e-10) for c in all_cats])
                
                real_probs = real_probs / real_probs.sum()
                syn_probs = syn_probs / syn_probs.sum()
                
                results[feature] = {
                    "kl_divergence": float(entropy(real_probs, syn_probs)),
                    "js_divergence": float(0.5 * entropy(real_probs, 0.5 * (real_probs + syn_probs)) +
                                          0.5 * entropy(syn_probs, 0.5 * (real_probs + syn_probs))),
                    "category_overlap": len(set(real_dist.index) & set(syn_dist.index)) / len(all_cats),
                }
        
        return results
    
    def compute_correlation_fidelity(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Evaluate how well synthetic data preserves feature correlations.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            features: Features to evaluate
            
        Returns:
            Dictionary with correlation metrics
        """
        if features is None:
            numerical, _ = self._detect_feature_types(real_data)
            features = numerical
        
        # Filter to available numerical features
        features = [f for f in features 
                   if f in real_data.columns and f in synthetic_data.columns
                   and real_data[f].dtype in [np.float64, np.int64, float, int]]
        
        if len(features) < 2:
            return {"correlation_difference": 0.0}
        
        # Compute correlation matrices
        real_corr = real_data[features].corr()
        syn_corr = synthetic_data[features].corr()
        
        # Compute Frobenius norm of difference
        diff = np.abs(real_corr.values - syn_corr.values)
        frobenius_norm = np.sqrt(np.sum(diff ** 2))
        
        # Normalize by matrix size
        n = len(features)
        normalized_diff = frobenius_norm / (n * n)
        
        return {
            "correlation_difference": float(normalized_diff),
            "max_correlation_error": float(np.max(diff)),
            "mean_correlation_error": float(np.mean(diff)),
        }
    
    def evaluate(
        self,
        real_data: pd.DataFrame,
        synthetic_data: pd.DataFrame,
        features: Optional[List[str]] = None,
    ) -> Dict[str, any]:
        """
        Run comprehensive fidelity evaluation.
        
        Args:
            real_data: Real dataset
            synthetic_data: Synthetic dataset
            features: Features to evaluate
            
        Returns:
            Dictionary with all fidelity metrics
        """
        logger.info("Computing fidelity metrics...")
        
        marginal_results = self.compute_marginal_fidelity(
            real_data, synthetic_data, features
        )
        
        correlation_results = self.compute_correlation_fidelity(
            real_data, synthetic_data, features
        )
        
        # Aggregate metrics
        all_kl = [m["kl_divergence"] for m in marginal_results.values()]
        
        results = {
            "marginal_fidelity": marginal_results,
            "correlation_fidelity": correlation_results,
            "summary": {
                "mean_kl_divergence": float(np.mean(all_kl)) if all_kl else 0.0,
                "max_kl_divergence": float(np.max(all_kl)) if all_kl else 0.0,
                "median_kl_divergence": float(np.median(all_kl)) if all_kl else 0.0,
                "correlation_error": correlation_results.get("mean_correlation_error", 0.0),
            }
        }
        
        self._results = results
        
        logger.info(f"Mean KL divergence: {results['summary']['mean_kl_divergence']:.4f}")
        logger.info(f"Max KL divergence: {results['summary']['max_kl_divergence']:.4f}")
        
        return results
    
    def get_worst_features(self, n: int = 10) -> List[Tuple[str, float]]:
        """Get the n features with worst KL divergence."""
        if not self._results or "marginal_fidelity" not in self._results:
            return []
        
        marginal = self._results["marginal_fidelity"]
        kl_scores = [(f, m["kl_divergence"]) for f, m in marginal.items()]
        kl_scores.sort(key=lambda x: x[1], reverse=True)
        
        return kl_scores[:n]

