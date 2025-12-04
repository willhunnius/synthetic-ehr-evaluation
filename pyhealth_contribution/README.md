# PyHealth Contribution: Synthetic EHR Data Evaluation

**Authors:** Will Hunnius, Jiesen Zhang  
**Course:** CS598 DL4H - Deep Learning for Healthcare  
**University:** University of Illinois Urbana-Champaign

---

## Contribution Type

**New Example/Use Case** - Demonstrating synthetic EHR data evaluation using PyHealth.

This contribution provides a comprehensive evaluation framework for synthetic Electronic Health Record (EHR) data, based on:

> Lin et al. (2025) "A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs" - JMLR CHIL 2025

## Quick Start

```python
from synthetic_ehr_evaluation_example import SyntheticDataEvaluator
import pandas as pd

# Load your data
real_data = pd.read_csv("real_ehr_data.csv")
synthetic_data = pd.read_csv("synthetic_ehr_data.csv")

# Evaluate synthetic data quality
evaluator = SyntheticDataEvaluator(target_column="mortality")
results = evaluator.evaluate(real_data, synthetic_data)

# Access results
print(f"TSTR AUC: {results['utility']['tstr_auc']:.3f}")
print(f"KL Divergence: {results['fidelity']['mean_kl']:.3f}")
print(f"Privacy Score: {results['privacy']['privacy_score']:.3f}")
```

## Files

| File | Description |
|------|-------------|
| `synthetic_ehr_evaluation_example.py` | Main example script with SyntheticDataEvaluator class |
| `example_synthetic_ehr_evaluation.ipynb` | Interactive Jupyter notebook with visualizations |
| `tests/test_evaluator.py` | Unit tests |
| `README.md` | This file |

## Evaluation Metrics

### 1. Fidelity (Distribution Matching)
- **KL Divergence**: Measures how well synthetic distributions match real data
- Lower values indicate better matching

### 2. Utility (TSTR Paradigm)
- **Train-on-Synthetic, Test-on-Real (TSTR)**: Train models on synthetic data, evaluate on real data
- Compare to baseline (TRTR: Train-on-Real, Test-on-Real)
- Smaller utility gap = higher quality synthetic data

### 3. Privacy (Membership Inference)
- Evaluate resistance to membership inference attacks
- Higher privacy score = better privacy preservation

## Interpretation Guide

| Metric | Good | Acceptable | Poor |
|--------|------|------------|------|
| TSTR AUC | > 0.80 | 0.65-0.80 | < 0.65 |
| Utility Gap | < 0.05 | 0.05-0.15 | > 0.15 |
| Mean KL Divergence | < 0.1 | 0.1-0.3 | > 0.3 |
| Privacy Score | > 0.8 | 0.6-0.8 | < 0.6 |

## Key Finding: Curse of Dimensionality

The original paper found that LLM performance degrades with more features:
- **10 features**: AUC ≈ 0.72-0.76 (acceptable)
- **83 features**: AUC ≈ 0.48-0.52 (near random)

## Running the Example

```bash
# Run standalone script
python synthetic_ehr_evaluation_example.py

# Or open the notebook
jupyter notebook example_synthetic_ehr_evaluation.ipynb
```

## Pull Request

**Target Branch:** `develop`  
**PR Link:** [To be added after submission]

## Integration with PyHealth

This example demonstrates evaluation techniques that can be used with PyHealth datasets:

```python
from pyhealth.datasets import MIMIC3Dataset, eICUDataset

# Load real data using PyHealth
dataset = MIMIC3Dataset(root="path/to/mimic3")

# Process and evaluate with our evaluator
# ... (see notebook for full example)
```

## Citation

```bibtex
@misc{hunnius2025synthetic,
  title={Synthetic EHR Evaluation Example for PyHealth},
  author={Hunnius, Will and Zhang, Jiesen},
  year={2025},
  note={CS598 DL4H - University of Illinois Urbana-Champaign}
}
```

## References

1. Lin et al. (2025). "A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs." *JMLR CHIL 2025*
2. Yang et al. (2023). "PyHealth: A Deep Learning Toolkit for Healthcare Applications." *KDD 2023*

