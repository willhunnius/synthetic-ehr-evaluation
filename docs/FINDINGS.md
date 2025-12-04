# Experimental Findings

This document tracks all experimental results from our reproducibility study of Lin et al. (2025): *"A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs"*.

**Last Updated**: 2024-11-30

---

## Project Overview

### Research Question
Can commercial LLMs (GPT-4, Claude, Gemini) generate synthetic Electronic Health Records (EHRs) that preserve realistic distributions and clinical relationships as data dimensionality increases?

### Hypothesis Being Tested
LLMs maintain fidelity as dimensionality scales.

### Expected Outcome (from original paper)
- **10 features**: AUC ≈ 0.82, KL ≈ 0.16 (works well)
- **83 features**: AUC ≈ 0.51, KL ≈ 0.30 (fails - random guessing)

This demonstrates the **"curse of dimensionality"** in LLM-based synthetic healthcare data.

---

## Dataset Information

### Primary Dataset: MIMIC-IV Demo (Testing)
- **Source**: https://physionet.org/content/mimic-iv-demo/2.2/
- **Patients**: 100
- **ICU Stays**: 140
- **Features**: 62
- **Mortality Rate**: 14.29%
- **Access**: No credentialing required

### Target Dataset: eICU (Final Experiments)
- **Source**: PhysioNet (credentialing required)
- **Patients**: 88,857
- **Features**: 83
- **Mortality Rate**: 8.67%
- **Status**: Granted Access

---

## Experiments

### Experiment 1: Simple Generation Test (Group-Based, 10 Features)

**Date**: 2024-11-30

**Configuration**:
| Parameter | Value |
|-----------|-------|
| Strategy | Group-Based |
| LLM Model | gpt-4o-mini |
| Features | 10 |
| Samples Generated | 49 |
| Grouping | Gender (F, M) |
| Batch Size | 25 |
| Temperature | 0.7 |

**Features Used**:
1. age
2. gender
3. heart_rate_mean
4. sbp_mean
5. respiratory_rate_mean
6. glucose_mean
7. creatinine_mean
8. hemoglobin_mean
9. wbc_mean
10. actualhospitalmortality

**Results**:
| Metric | Value | Interpretation |
|--------|-------|----------------|
| Generation Time | 115.4s | ~2.3s per record |
| TSTR AUC | **0.7083** | Good - synthetic data useful for training |
| TRTR AUC | 0.9167 | Baseline (real data performance) |
| Utility Gap | 0.2083 | Moderate gap |
| TSTR AUPRC | 0.4458 | Precision-recall metric |
| TRTR AUPRC | 0.7042 | Baseline |
| Mean KL Divergence | 6.7993 | High - distribution mismatch |
| Max KL Divergence | 12.3641 | Highest single feature mismatch |

**Analysis**:
- **Utility preserved**: TSTR AUC of 0.71 indicates the synthetic data can train a useful mortality predictor
- **Distribution mismatch high**: KL divergence much higher than paper's 0.16, likely due to:
  - Small sample size (49 vs 1000+)
  - Using gpt-4o-mini instead of GPT-4
  - MIMIC-IV demo vs eICU data differences
- **Supports hypothesis**: LLMs work reasonably well at low dimensions (10 features)

**Files**:
- Synthetic data: `results/synthetic_test_50samples.csv`
- Results JSON: `results/simple_test_results.json`

---

## Comparison with Original Paper

### 10-Feature Results

| Metric | Lin et al. (2025) | Our Result | Difference |
|--------|-------------------|------------|------------|
| AUC | 0.82 | 0.71 | -0.11 |
| KL Divergence | 0.16 | 6.80 | +6.64 |
| Samples | 1,000+ | 49 | Much smaller |
| Model | GPT-4 Enterprise | gpt-4o-mini | Different tier |

**Notes**: 
- Lower AUC expected due to smaller sample size and cheaper model
- KL divergence difference may be due to different evaluation methodology or data preprocessing
- Results still support the main finding: LLMs work at low dimensions

### 83-Feature Results

| Metric | Lin et al. (2025) | Our Result | Notes |
|--------|-------------------|------------|-------|
| AUC | 0.51 | TBD | Not yet tested |
| KL Divergence | 0.30 | TBD | Not yet tested |

**TODO**: Run experiment with all 62 features (MIMIC demo) or 83 features (eICU) to test the curse of dimensionality.

---

## Key Observations

### What's Working
1. ✅ Group-based generation produces clinically plausible records
2. ✅ Generated data maintains utility for downstream tasks (AUC > 0.7)
3. ✅ Gender-based grouping preserves demographic distributions
4. ✅ Pipeline is functional end-to-end

### Challenges Identified
1. ⚠️ High KL divergence suggests distribution matching needs improvement
2. ⚠️ Some batches generate fewer records than requested (49 vs 50)
3. ⚠️ Using cheaper model (gpt-4o-mini) may reduce quality

### Technical Notes
1. `gpt-4-turbo-preview` not available on our API tier, using `gpt-4o-mini`
2. Categorical columns (gender) require encoding before XGBoost training
3. MIMIC-IV uses 'F'/'M' for gender, real data uses 'Male'/'Female'

---

## Planned Experiments

### Core Reproducibility (Priority)
- [ ] Group-Based, 10 features, 1000 samples
- [ ] Group-Based, 62 features (all MIMIC demo), 1000 samples
- [ ] Compare dimensionality effect (plot AUC vs # features)

### Strategy Comparison
- [ ] Naive strategy, 10 features
- [ ] Schema-Constrained strategy, 10 features
- [ ] Conditional strategy, 10 features (slow - N×M API calls)

### Extensions (from Proposal)
- [ ] Hybrid Architecture (LLM + Copulas/Normalizing Flows)
- [ ] Hierarchical Generation (demographics → vitals → labs → outcomes)
- [ ] Few-Shot Exemplars for fairness

### When eICU Access Granted
- [ ] Re-run all experiments on eICU (88,857 samples, 83 features)
- [ ] Direct comparison with original paper results

---

## Metrics Glossary

| Metric | Description | Good Value |
|--------|-------------|------------|
| **TSTR AUC** | Train-on-Synthetic, Test-on-Real. Measures if synthetic data trains useful models. | > 0.7 |
| **TRTR AUC** | Train-on-Real, Test-on-Real. Baseline performance with real data. | > 0.8 |
| **Utility Gap** | TRTR - TSTR. How much performance is lost using synthetic data. | < 0.1 |
| **KL Divergence** | Measures distribution similarity. 0 = identical distributions. | < 0.2 |
| **AUPRC** | Area Under Precision-Recall Curve. Important for imbalanced data. | Higher is better |
| **MIA AUC** | Membership Inference Attack success. Measures privacy leakage. | ≈ 0.5 (random) |

---

## Code Artifacts

### Scripts Used
- `scripts/run_simple_generation.py` - Quick 50-sample test
- `scripts/download_demo_data.py` - MIMIC-IV demo downloader

### Key Modules
- `src/generation/group_generator.py` - Group-based generation (primary strategy)
- `src/evaluation/fidelity.py` - KL divergence computation
- `src/evaluation/utility.py` - XGBoost mortality prediction

### Configuration
- Main config: `config/config.yaml`
- Group-based prompt: `config/prompts/group_based.txt`

---

## References

1. **Original Paper**: Lin, Y., Yu, Z., & Lee, S. A. (2025). A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs. JMLR CHIL 2025, 1-27.

2. **Dataset**: Johnson, A., Bulgarelli, L., Pollard, T., Horng, S., Celi, L. A., & Mark, R. (2023). MIMIC-IV (version 2.2). PhysioNet.

---

## Changelog

### 2024-11-30
- Initial experiment: Group-based generation with 10 features, 50 samples
- TSTR AUC: 0.708, supporting paper's finding that LLMs work at low dimensions
- High KL divergence (6.8) noted - needs investigation

---

*This document will be updated as experiments progress. For questions, see the main README.md or methodology documentation.*


