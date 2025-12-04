# Methodology Documentation

Detailed documentation of the methodology used in this reproducibility study, based on Lin et al. (2025).

---

## 📖 Original Paper Summary

### Citation
> Yihan Lin, Zhirong Yu, and Simon A. Lee. "A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs." JMLR CHIL 2025, 1-27, 2025.

### Key Research Question
Can commercial LLMs preserve realistic distributions and clinical relationships in synthetic EHR generation as data dimensionality increases?

### Main Finding
**The curse of dimensionality**: LLMs perform well at low dimensions but fail at high dimensions.

| Features | KL Divergence | AUC (Mortality) |
|----------|---------------|-----------------|
| 10 | 0.16 | 0.82 |
| 83 | 0.30 | 0.51 |

---

## 🏥 Dataset: eICU Collaborative Research Database

### Overview
| Attribute | Value |
|-----------|-------|
| Total Samples | 88,857 |
| Total Features | 83 |
| Mortality Rate | 8.67% |
| Source | 200,000+ ICU admissions across 335 hospitals |

### Feature Categories

#### Demographics (8 features)
- `age`: Patient age (years)
- `gender`: Male/Female
- `ethnicity`: Categorical
- `admissionheight`: Height (cm)
- `admissionweight`: Weight (kg)
- `unittype`: ICU unit type
- `unitadmitsource`: Admission source
- `unitstaytype`: Stay type

#### Vital Signs (12 features)
- `heartrate_mean`, `heartrate_min`, `heartrate_max`
- `systemicsystolic_mean`, `systemicsystolic_min`, `systemicsystolic_max`
- `systemicdiastolic_mean`, `systemicdiastolic_min`, `systemicdiastolic_max`
- `temperature_mean`
- `respiratoryrate_mean`
- `spo2_mean`

#### Laboratory Values (50+ features)
- Metabolic panel: glucose, BUN, creatinine, electrolytes
- Liver function: bilirubin, ALT, AST, albumin
- Hematology: WBC, hemoglobin, hematocrit, platelets
- Coagulation: PT, INR, PTT
- Blood gases: pH, pO2, pCO2, bicarbonate

#### Severity Scores (8 features)
- `apachescore`: APACHE II/III score
- `predictedhospitalmortality`: Model-predicted mortality
- `actualhospitalmortality`: **Target variable**

### Feature Subsets

**10-Feature Subset** (Optimal for LLMs):
```
age, gender, admissionweight, heartrate_mean, systemicsystolic_mean,
respiratoryrate_mean, glucose_mean, creatinine_mean, wbc_mean, 
actualhospitalmortality
```

**83-Feature Subset** (Full challenge):
All available features after preprocessing.

---

## 🤖 Prompting Strategies

### Strategy 1: Naive Generation

**Concept**: Provide a single example and ask LLM to generate similar records.

```
You are a medical data generator. Generate synthetic patient records
similar to this example:

Example:
age: 65, gender: Male, heartrate: 78, mortality: 0

Generate 10 new patient records in the same format.
```

**Pros**: Simple, fast
**Cons**: Poor distribution preservation, ignores correlations

### Strategy 2: Schema-Constrained Generation

**Concept**: Provide explicit rules and constraints for each feature.

```
Generate synthetic ICU patient records following these rules:

Feature Constraints:
- age: integer, range [18, 90], mean ~62
- gender: categorical ["Male", "Female"], ratio ~55:45
- heartrate: integer, range [40, 180], mean ~82
- glucose: float, range [50, 400], mean ~140
- mortality: binary [0, 1], rate ~8.7%

Clinical Rules:
- If age > 75, mortality rate increases by 15%
- If heartrate > 120, glucose tends to be elevated
- Creatinine and BUN are positively correlated

Generate 10 records following these constraints.
```

**Pros**: Better distribution matching
**Cons**: Requires domain knowledge, may miss complex correlations

### Strategy 3: Conditional Generation

**Concept**: Generate features sequentially, conditioning on previously generated values.

Mathematical formulation:
$$P(x) = \prod_{i=1}^{N} P(x_i \mid x_1, x_2, \ldots, x_{i-1})$$

```
Step 1: Generate age for a patient
Response: 72

Step 2: Given age=72, generate gender
Response: Male

Step 3: Given age=72, gender=Male, generate heartrate
Response: 85

... continue for all features
```

**Pros**: Captures inter-feature dependencies
**Cons**: Slow (N API calls per record), error propagation

### Strategy 4: Group-Based Generation (Primary Focus)

**Concept**: Condition generation on demographic groups to maintain subgroup distributions.

Mathematical formulation:
$$P(x \mid G = g)$$

where G is a demographic grouping variable.

```
Generate ICU patient records for the following demographic group:

Group: Male patients aged 60-75

Based on this cohort's typical characteristics:
- Average heart rate: ~78 bpm
- Average systolic BP: ~125 mmHg
- Mortality rate: ~12%

Generate 100 patient records for this demographic group.
```

**Pros**: Preserves demographic fairness, good distribution matching
**Cons**: Requires demographic stratification, potential mode collapse within groups

---

## 📏 Evaluation Metrics

### 1. Fidelity: KL Divergence

Measures how well synthetic data matches real data distributions.

$$D_{KL}(P \| Q) = \sum_{x} P(x) \log \frac{P(x)}{Q(x)}$$

**Implementation**:
```python
from scipy.stats import entropy

def kl_divergence(real_data, synthetic_data, n_bins=50):
    """Calculate KL divergence for each feature."""
    kl_scores = {}
    
    for column in real_data.columns:
        # Create histograms
        real_hist, bin_edges = np.histogram(
            real_data[column], bins=n_bins, density=True
        )
        syn_hist, _ = np.histogram(
            synthetic_data[column], bins=bin_edges, density=True
        )
        
        # Add small epsilon to avoid log(0)
        real_hist = real_hist + 1e-10
        syn_hist = syn_hist + 1e-10
        
        # Normalize
        real_hist = real_hist / real_hist.sum()
        syn_hist = syn_hist / syn_hist.sum()
        
        kl_scores[column] = entropy(real_hist, syn_hist)
    
    return kl_scores
```

**Interpretation**:
| KL Divergence | Quality |
|---------------|---------|
| < 0.1 | Excellent |
| 0.1 - 0.2 | Good |
| 0.2 - 0.5 | Moderate |
| > 0.5 | Poor |

### 2. Utility: ICU Mortality Prediction

Train-on-synthetic, test-on-real paradigm.

**Model**: XGBoost classifier

```python
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

def evaluate_utility(synthetic_train, real_test, target='mortality'):
    X_train = synthetic_train.drop(columns=[target])
    y_train = synthetic_train[target]
    X_test = real_test.drop(columns=[target])
    y_test = real_test[target]
    
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict_proba(X_test)[:, 1]
    
    return {
        'auc': roc_auc_score(y_test, y_pred),
        'auprc': average_precision_score(y_test, y_pred)
    }
```

**Expected Results**:
| Features | Train Data | AUC | AUPRC |
|----------|------------|-----|-------|
| 10 | Real | ~0.85 | ~0.35 |
| 10 | Synthetic | ~0.81 | ~0.30 |
| 83 | Real | ~0.87 | ~0.40 |
| 83 | Synthetic | ~0.51 | ~0.10 |

### 3. Privacy: Membership Inference Attack

Evaluates if synthetic data leaks information about training samples.

```python
def membership_inference_attack(real_train, real_test, synthetic):
    """
    Train a classifier to distinguish training data from test data
    when both are mixed with synthetic data.
    """
    # If attack AUC > 0.6, privacy may be compromised
    pass
```

### 4. Fairness: Demographic Parity

Measures if synthetic data preserves fairness across groups.

```python
def demographic_fairness(real_data, synthetic_data, 
                          sensitive_attr='ethnicity', 
                          target='mortality'):
    real_rates = real_data.groupby(sensitive_attr)[target].mean()
    syn_rates = synthetic_data.groupby(sensitive_attr)[target].mean()
    
    # KL divergence of rates across groups
    return entropy(real_rates, syn_rates)
```

---

## 🧪 Experimental Design

### Independent Variables
1. **Feature dimensionality**: 10, 83
2. **Sample size**: 1,000, 10,000
3. **Prompting strategy**: Group-Based (primary)
4. **LLM model**: GPT-4 (primary)

### Dependent Variables
1. KL divergence (fidelity)
2. AUC/AUPRC (utility)
3. MIA success rate (privacy)
4. Demographic KL (fairness)

### Control Variables
- Random seed: 42
- Train/test split: 80/20
- XGBoost hyperparameters: fixed
- Temperature: 0.7 (default)

### Experimental Configurations

| Config ID | Features | Samples | Strategy | Notes |
|-----------|----------|---------|----------|-------|
| GB-10-1K | 10 | 1,000 | Group-Based | Core |
| GB-10-10K | 10 | 10,000 | Group-Based | Core |
| GB-83-1K | 83 | 1,000 | Group-Based | Core |
| GB-83-10K | 83 | 10,000 | Group-Based | Core |
| HB-83-10K | 83 | 10,000 | Hybrid | Extension |

---

## 🔬 Extensions

### Extension 1: Hybrid Architecture

Combine LLM semantic understanding with statistical models.

**Approach**:
1. Use LLM to generate 10 anchor features
2. Use Copulas/Normalizing Flows to generate remaining 73 features
3. Condition statistical model on LLM-generated anchors

```python
# Pseudocode
anchor_features = llm_generate(10_features, prompt)
remaining_features = copula_model.sample(
    n_samples, 
    conditional_on=anchor_features
)
full_record = concat(anchor_features, remaining_features)
```

### Extension 2: Hierarchical Generation

Generate features in clinically meaningful groups.

**Order**:
1. Demographics → 
2. Vital Signs → 
3. Laboratory Values → 
4. Severity Scores → 
5. Outcomes

Each group conditions on previously generated groups.

---

## 📚 References

1. Lin, Y., Yu, Z., & Lee, S. A. (2025). A Case Study Exploring the Current Landscape of Synthetic Medical Record Generation with Commercial LLMs. JMLR CHIL.

2. Borisov, V., et al. (2023). Language models are realistic tabular data generators. arXiv:2210.06280.

3. Chen, R. J., et al. (2023). Algorithmic fairness in artificial intelligence for medicine and healthcare. Nature Biomedical Engineering.

4. Goetz, L., et al. (2024). Generalization—a key challenge for responsible AI in patient-facing clinical applications. npj Digital Medicine.

