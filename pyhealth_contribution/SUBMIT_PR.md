# How to Submit Your PyHealth Contribution

## Step-by-Step Guide

### 1. Fork the PyHealth Repository

1. Go to: https://github.com/sunlabuiuc/PyHealth
2. Click the **Fork** button (top right)
3. This creates your own copy at `https://github.com/YOUR_USERNAME/PyHealth`

### 2. Clone Your Fork

```bash
git clone https://github.com/YOUR_USERNAME/PyHealth.git
cd PyHealth
```

### 3. Add the Upstream Remote

```bash
git remote add upstream https://github.com/sunlabuiuc/PyHealth.git
```

### 4. Create a Feature Branch from `develop`

```bash
# Fetch the latest from upstream
git fetch upstream

# Create your feature branch from develop
git checkout -b synthetic-ehr-evaluation upstream/develop
```

### 5. Copy Your Contribution Files

Copy the following files to the PyHealth `examples/` directory:

```bash
# From your project directory:
cp pyhealth_contribution/synthetic_ehr_evaluation_example.py PyHealth/examples/
cp pyhealth_contribution/example_synthetic_ehr_evaluation.ipynb PyHealth/examples/
```

### 6. Verify Your Code

```bash
# Install dependencies
pip install -e .

# Run the example to verify it works
python examples/synthetic_ehr_evaluation_example.py

# Run tests (if applicable)
pytest tests/ -v
```

### 7. Commit Your Changes

```bash
git add examples/synthetic_ehr_evaluation_example.py
git add examples/example_synthetic_ehr_evaluation.ipynb

git commit -m "Add synthetic EHR evaluation example

- Implements evaluation framework from Lin et al. (2025)
- Includes fidelity (KL divergence), utility (TSTR), and privacy metrics
- Provides interactive notebook with visualizations
- Contributes to CS598 DL4H reproducibility project"
```

### 8. Push to Your Fork

```bash
git push origin synthetic-ehr-evaluation
```

### 9. Create the Pull Request

1. Go to: https://github.com/sunlabuiuc/PyHealth
2. Click **Pull Requests** → **New Pull Request**
3. Click **compare across forks**
4. Set:
   - Base repository: `sunlabuiuc/PyHealth`
   - Base branch: `develop`  ← **IMPORTANT: Target `develop`, not `main`!**
   - Head repository: `YOUR_USERNAME/PyHealth`
   - Head branch: `synthetic-ehr-evaluation`
5. Click **Create Pull Request**

### 10. Fill in PR Description

Use this template:

```markdown
## Synthetic EHR Data Evaluation Example

### Description
This PR adds a comprehensive example demonstrating how to evaluate synthetic Electronic Health Record (EHR) data quality using PyHealth.

### Contribution Type
- [x] New example/use case

### Based On
Lin et al. (2025) "A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs" - JMLR CHIL 2025

### Files Added
- `examples/synthetic_ehr_evaluation_example.py` - Main example script
- `examples/example_synthetic_ehr_evaluation.ipynb` - Interactive notebook

### Features
- **Fidelity Metrics**: KL divergence for distribution matching
- **Utility Metrics**: TSTR (Train-Synthetic, Test-Real) evaluation
- **Privacy Metrics**: Membership inference attack evaluation
- **Visualizations**: Distribution comparisons, ROC curves, summary charts

### Usage
```python
from synthetic_ehr_evaluation_example import SyntheticDataEvaluator

evaluator = SyntheticDataEvaluator(target_column="mortality")
results = evaluator.evaluate(real_data, synthetic_data)
print(f"TSTR AUC: {results['utility']['tstr_auc']:.3f}")
```

### Course Information
- **Course**: CS598 DL4H - Deep Learning for Healthcare
- **University**: University of Illinois Urbana-Champaign
- **Authors**: Will Hunnius, Jiesen Zhang

### Checklist
- [x] Code follows PEP8 style guidelines
- [x] Added docstrings with Google style
- [x] Example runs without errors
- [x] Notebook is well-documented
```

---

## After Submission

1. **Wait for Review**: PyHealth maintainers will review your PR
2. **Address Feedback**: Make any requested changes
3. **Get Merged**: Once approved, your contribution will be merged!

## Troubleshooting

### If your PR is not targeting `develop`:
Close the PR and create a new one, making sure to select `develop` as the base branch.

### If you get merge conflicts:
```bash
git fetch upstream
git rebase upstream/develop
# Fix conflicts if any
git push --force origin synthetic-ehr-evaluation
```

### If tests fail:
- Check the CI output in the PR
- Fix any issues locally
- Push the fixes

---

## Questions?

- PyHealth Documentation: https://pyhealth.readthedocs.io/
- PyHealth GitHub Issues: https://github.com/sunlabuiuc/PyHealth/issues
- Course Staff: Contact via course channels

