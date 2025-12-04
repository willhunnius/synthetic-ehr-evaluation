"""
Visualization Utilities

Functions for plotting distributions, results, and comparisons.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_distributions(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    features: Optional[List[str]] = None,
    n_cols: int = 4,
    figsize: Optional[Tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot distribution comparisons between real and synthetic data.
    
    Args:
        real_data: Real dataset
        synthetic_data: Synthetic dataset
        features: Features to plot (None for all numerical)
        n_cols: Number of columns in subplot grid
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    if features is None:
        features = real_data.select_dtypes(include=[np.number]).columns.tolist()
    
    n_features = len(features)
    n_rows = (n_features + n_cols - 1) // n_cols
    
    if figsize is None:
        figsize = (4 * n_cols, 3 * n_rows)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for i, feature in enumerate(features):
        ax = axes[i]
        
        # Plot histograms
        ax.hist(
            real_data[feature].dropna(),
            bins=30,
            alpha=0.5,
            label="Real",
            density=True,
            color="blue",
        )
        ax.hist(
            synthetic_data[feature].dropna(),
            bins=30,
            alpha=0.5,
            label="Synthetic",
            density=True,
            color="orange",
        )
        
        ax.set_title(feature, fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
    
    # Hide empty subplots
    for i in range(n_features, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved distribution plot to {save_path}")
    
    return fig


def plot_kl_divergence(
    kl_scores: Dict[str, float],
    title: str = "KL Divergence by Feature",
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot KL divergence scores as a bar chart.
    
    Args:
        kl_scores: Dictionary of feature -> KL score
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    # Sort by KL score
    sorted_items = sorted(kl_scores.items(), key=lambda x: x[1], reverse=True)
    features = [item[0] for item in sorted_items]
    scores = [item[1] for item in sorted_items]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color by score level
    colors = ["green" if s < 0.1 else "orange" if s < 0.3 else "red" for s in scores]
    
    bars = ax.barh(range(len(features)), scores, color=colors)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=8)
    ax.set_xlabel("KL Divergence")
    ax.set_title(title)
    
    # Add threshold lines
    ax.axvline(x=0.1, color="green", linestyle="--", alpha=0.5, label="Excellent (<0.1)")
    ax.axvline(x=0.3, color="orange", linestyle="--", alpha=0.5, label="Moderate (<0.3)")
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved KL divergence plot to {save_path}")
    
    return fig


def plot_dimensionality_results(
    results: pd.DataFrame,
    x_col: str = "n_features",
    y_cols: List[str] = ["auc", "kl_divergence"],
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot results across different dimensionalities.
    
    Args:
        results: DataFrame with experiment results
        x_col: Column for x-axis
        y_cols: Columns to plot on y-axis
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, len(y_cols), figsize=figsize)
    
    if len(y_cols) == 1:
        axes = [axes]
    
    for ax, y_col in zip(axes, y_cols):
        ax.plot(
            results[x_col],
            results[y_col],
            marker="o",
            markersize=10,
            linewidth=2,
        )
        ax.set_xlabel("Number of Features")
        ax.set_ylabel(y_col.upper() if y_col == "auc" else y_col.replace("_", " ").title())
        ax.set_title(f"{y_col.replace('_', ' ').title()} vs Dimensionality")
        ax.grid(True, alpha=0.3)
        
        # Add reference lines for AUC
        if y_col == "auc":
            ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Random")
            ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved dimensionality results to {save_path}")
    
    return fig


def plot_comparison_table(
    original_results: pd.DataFrame,
    reproduced_results: pd.DataFrame,
    metrics: List[str] = ["auc", "auprc", "kl_divergence"],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Create a comparison table between original and reproduced results.
    
    Args:
        original_results: Results from original paper
        reproduced_results: Our reproduced results
        metrics: Metrics to compare
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    
    # Create comparison data
    comparison_data = []
    for _, orig_row in original_results.iterrows():
        config = orig_row.get("config", "Unknown")
        row_data = [config]
        
        for metric in metrics:
            orig_val = orig_row.get(metric, "N/A")
            
            # Find matching reproduced result
            repro_row = reproduced_results[
                reproduced_results["config"] == config
            ]
            if len(repro_row) > 0:
                repro_val = repro_row[metric].values[0]
                diff = repro_val - orig_val if isinstance(orig_val, (int, float)) else "N/A"
            else:
                repro_val = "N/A"
                diff = "N/A"
            
            row_data.extend([
                f"{orig_val:.3f}" if isinstance(orig_val, (int, float)) else orig_val,
                f"{repro_val:.3f}" if isinstance(repro_val, (int, float)) else repro_val,
                f"{diff:+.3f}" if isinstance(diff, (int, float)) else diff,
            ])
        comparison_data.append(row_data)
    
    # Create column headers
    col_headers = ["Config"]
    for metric in metrics:
        col_headers.extend([f"{metric} (Orig)", f"{metric} (Repr)", "Δ"])
    
    table = ax.table(
        cellText=comparison_data,
        colLabels=col_headers,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    
    plt.title("Original vs Reproduced Results", fontsize=14, pad=20)
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved comparison table to {save_path}")
    
    return fig


def plot_roc_curves(
    y_true_list: List[np.ndarray],
    y_pred_list: List[np.ndarray],
    labels: List[str],
    figsize: Tuple[int, int] = (8, 8),
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot ROC curves for multiple models/configurations.
    
    Args:
        y_true_list: List of true labels
        y_pred_list: List of predicted probabilities
        labels: List of configuration labels
        figsize: Figure size
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    from sklearn.metrics import roc_curve, auc
    
    fig, ax = plt.subplots(figsize=figsize)
    
    for y_true, y_pred, label in zip(y_true_list, y_pred_list, labels):
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc:.3f})")
    
    ax.plot([0, 1], [0, 1], "k--", lw=2, label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved ROC curves to {save_path}")
    
    return fig


def plot_results(
    results_df: pd.DataFrame,
    output_dir: Union[str, Path],
    prefix: str = "",
) -> None:
    """
    Generate all result plots and save to output directory.
    
    Args:
        results_df: DataFrame with all results
        output_dir: Directory to save plots
        prefix: Prefix for filenames
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot dimensionality effects
    if "n_features" in results_df.columns:
        plot_dimensionality_results(
            results_df,
            save_path=output_dir / f"{prefix}dimensionality_effect.png"
        )
    
    # Plot metrics summary
    fig, ax = plt.subplots(figsize=(10, 6))
    results_df.plot(
        kind="bar",
        x="config" if "config" in results_df.columns else results_df.index,
        y=["auc", "auprc"] if "auprc" in results_df.columns else ["auc"],
        ax=ax,
    )
    ax.set_title("Model Performance by Configuration")
    ax.set_ylabel("Score")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(output_dir / f"{prefix}performance_summary.png", dpi=150)
    
    logger.info(f"Saved all plots to {output_dir}")

