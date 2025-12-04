# Evaluating Commercial LLMs for Synthetic EHR Generation: A Reproducibility and Extension Study

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Project Overview

This project reproduces and extends the work of **Lin et al. (2025)**: *"A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs"* (JMLR CHIL 2025).

### Research Question
> Can commercial LLMs preserve realistic distributions and clinical relationships in synthetic EHR generation as data dimensionality increases?

### Key Findings from Original Paper
- LLMs perform well at **low dimensions** (10 features): AUC = 0.82, KL = 0.16
- LLMs **fail at high dimensions** (83 features): AUC = 0.51, KL = 0.30
- Demonstrates the **curse of dimensionality** in LLM-based synthetic healthcare data

---

## 🏗️ Project Structure

```
DL4H_Final_Project/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── config/
│   ├── config.yaml                   # Main configuration
│   └── prompts/                      # LLM prompt templates
│       ├── naive.txt
│       ├── schema_constrained.txt
│       ├── conditional.txt
│       └── group_based.txt
├── data/
│   ├── raw/                          # Original eICU/MIMIC data (gitignored)
│   ├── processed/                    # Preprocessed datasets
│   └── synthetic/                    # Generated synthetic data
├── docs/
│   ├── DATA_ACCESS.md               # Data access instructions
│   ├── SETUP.md                     # Environment setup guide
│   └── METHODOLOGY.md               # Detailed methodology
├── notebooks/
│   ├── 01_data_exploration.ipynb    # EDA notebook
│   ├── 02_data_preprocessing.ipynb  # Preprocessing pipeline
│   ├── 03_synthetic_generation.ipynb # LLM generation
│   └── 04_evaluation.ipynb          # Metrics & analysis
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py         # Data preprocessing
│   │   ├── feature_selection.py     # Feature subset selection
│   │   └── loader.py                # Data loading utilities
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── base_generator.py        # Base generator class
│   │   ├── naive_generator.py       # Naive prompting
│   │   ├── schema_generator.py      # Schema-constrained
│   │   ├── conditional_generator.py # Conditional generation
│   │   └── group_generator.py       # Group-based generation
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── fidelity.py              # KL divergence metrics
│   │   ├── utility.py               # Downstream task (XGBoost)
│   │   ├── privacy.py               # Membership inference
│   │   └── fairness.py              # Demographic fairness
│   └── utils/
│       ├── __init__.py
│       ├── llm_client.py            # LLM API wrapper
│       └── visualization.py         # Plotting utilities
├── experiments/
│   ├── run_experiment.py            # Main experiment runner
│   └── configs/                     # Experiment configurations
├── results/
│   ├── figures/                     # Generated plots
│   ├── tables/                      # Result tables
│   └── logs/                        # Experiment logs
├── tests/
│   └── test_*.py                    # Unit tests
└── pyhealth_contribution/
    └── README.md                    # PyHealth PR documentation
```

---

## 🚀 Quick Start

### 1. Clone and Setup Environment

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/DL4H_Final_Project.git
cd DL4H_Final_Project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
# Create .env file (never commit this!)
cp .env.example .env

# Edit .env with your API keys
# OPENAI_API_KEY=your_key_here
```

### 3. Obtain Data Access

See [docs/DATA_ACCESS.md](docs/DATA_ACCESS.md) for detailed instructions on obtaining eICU/MIMIC data access through PhysioNet.

### 4. Run Experiments

```bash
# Preprocess data
python -m src.data.preprocessing

# Generate synthetic data
python experiments/run_experiment.py --config experiments/configs/group_based_10feat.yaml

# Evaluate results
python -m src.evaluation.run_evaluation
```

---

## 📊 Experiments

### Core Configurations (from Proposal)

| Config | Features | Samples | Strategy | Expected AUC |
|--------|----------|---------|----------|--------------|
| 1 | 10 | 1,000 | Group-Based | ~0.81 |
| 2 | 10 | 10,000 | Group-Based | ~0.81 |
| 3 | 83 | 1,000 | Group-Based | ~0.51 |
| 4 | 83 | 10,000 | Group-Based | ~0.51 |

### Prompting Strategies

1. **Naive**: Single example in prompt
2. **Schema-Constrained**: Explicit rules/constraints for each feature
3. **Conditional**: Sequential factorization P(x) = Π P(xᵢ | x₁,...,xᵢ₋₁)
4. **Group-Based**: Demographic conditioning P(x | G=g)

### Evaluation Metrics

| Category | Metric | Description |
|----------|--------|-------------|
| Fidelity | KL Divergence | Distribution similarity |
| Utility | AUC/AUPRC | ICU mortality prediction |
| Privacy | MIA Success Rate | Membership inference attack |
| Fairness | Demographic KL | Fairness across groups |

---

## 🔬 Extensions

### 1. Hybrid Architecture (Primary Extension)
Combine LLMs for semantic relationships with specialized models (Copulas, Normalizing Flows) for statistical dependencies.

### 2. Hierarchical Generation
Generate features in clinically meaningful groups:
Demographics → Vitals → Labs → Outcomes

### 3. Few-Shot Exemplars
Test diverse patient archetypes for improved fairness.

---

## 📚 Citation

### Original Paper
```bibtex
@article{lin2025synthetic,
  title={A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs},
  author={Lin, Yihan and Yu, Zhirong and Lee, Simon A.},
  journal={JMLR CHIL},
  pages={1--27},
  year={2025}
}
```

### This Reproducibility Study
```bibtex
@misc{hunnicutt2025synthetic,
  title={Evaluating Commercial LLMs for Synthetic EHR Generation: A Reproducibility Study},
  author={Hunnicutt, W. and [Team Members]},
  year={2025},
  note={CS598 DL4H Final Project, University of Illinois}
}
```

---

## 👥 Team

- **[Will Hunnius]** - [Role]
- **[Jiesen Zhang]** - [Role]

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Original authors: Yihan Lin, Zhirong Yu, and Simon A. Lee
- CS598 DL4H Course Staff
- PhysioNet for providing data access
- PyHealth community

