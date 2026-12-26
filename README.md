# Quantum Alpha — Customer Churn Prediction Challenge

[![Python](https://img.shields.io/badge/Python-3.13.3-blue.svg)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/Model-CatBoostClassifier-yellow.svg)](https://catboost.ai/)
[![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Metric](https://img.shields.io/badge/Eval%20Metric-F1%20Score-brightgreen.svg)]()
[![Kaggle Score](https://img.shields.io/badge/Kaggle%20Public%20F1-0.91044-success.svg)]()

End-to-end machine learning solution for the **Quantum Alpha Predictive Analytics Challenge** on Kaggle. The objective is to predict whether a bank customer will churn (`exit_status = 1`) or remain (`exit_status = 0`) based on demographic, account, and behavioral features, optimizing for the **F1 Score** on a hidden test set.

---

## Key Results

| Metric | Score | Notes |
| :--- | :---: | :--- |
| **Kaggle Leaderboard F1 Score** | **0.91044** | Evaluated on hidden ground-truth `exit_status` labels |
| **Validation F1 (default 0.50 threshold)** | `0.6286` | Stratified 80/20 split (`random_state=42`) |
| **Validation F1 (tuned threshold `0.64`)** | `0.6460` | Grid search over `[0.20, 0.80]` step `0.01` |
| **Best Validation Iteration** | `279` | Early selection via `use_best_model=True` |

---

## Dataset Overview

The competition provides two tabular datasets:
- **`train.csv`**: **90,000 rows × 14 columns** (includes target `exit_status`)
- **`test.csv`**: **30,000 rows × 13 columns** (target `exit_status` is hidden; evaluated by Kaggle)
- **Submission format**: `id, exit_status` (`30,000` rows)

### Target Distribution (`exit_status`)
The dataset exhibits moderate **class imbalance**:
- **`0` (Retained)**: `70,956` samples (**78.84%**)
- **`1` (Churned)**: `19,044` samples (**21.16%**)

### Missing Values (Training Set)
| Column | Missing Count | Imputation Strategy |
| :--- | :---: | :--- |
| `credit_score` | 9,556 | Median (fit on train) |
| `acc_balance` | 7,257 | Median (fit on train) |
| `country` | 6,021 | Mode (fit on train) |
| `prod_count` | 4,863 | Median (fit on train) |

*(All other columns have `0` missing values; test set missing values are imputed using training-set statistics to prevent data leakage.)*

### Feature Dictionary
| Feature | Type | Description |
| :--- | :--- | :--- |
| `id` | `int64` | Row identifier (dropped during training, kept for submission) |
| `customer_id` | `int64` | Customer identifier |
| `last_name` | `str` | Customer surname (high-cardinality: **18,247** unique values) |
| `credit_score` | `float64` | Credit score (350 – 850) |
| `country` | `str` | Customer country (e.g., France, Spain, Germany) |
| `gender` | `str` | Customer gender |
| `age` | `float64` | Age in years (18 – 92) |
| `tenure` | `int64` | Years with the bank (0 – 10) |
| `acc_balance` | `float64` | Account balance (0.00 – 250,898.09) |
| `prod_count` | `float64` | Number of bank products held (1 – 4) |
| `has_card` | `float64` | Credit card ownership flag (0 / 1) |
| `is_active` | `float64` | Active membership flag (0 / 1) |
| `estimated_salary` | `float64` | Estimated annual salary |
| `exit_status` | `int64` | **Target**: `1` = exited, `0` = retained |

---

## Feature Engineering

Four domain-informed interaction features were engineered on both train and test sets before imputation:

1. **`balance_salary_ratio`** = `acc_balance / (estimated_salary + 1)`  
   Measures wealth concentration relative to income.
2. **`balance_per_product`** = `acc_balance / (prod_count + 1)`  
   Captures average capital allocated per bank product.
3. **`active_products`** = `is_active * prod_count`  
   Combines engagement status with product stickiness (ranked **#3 most important feature**).
4. **`age_credit_ratio`** = `age / (credit_score + 1)`  
   Represents lifecycle stage relative to creditworthiness.

---

## Modeling Approach

### Algorithm: CatBoost Classifier
`CatBoostClassifier` was selected for its native handling of high-cardinality categorical features (`last_name`, `country`, `gender`) via ordered target statistics—avoiding dimensionality explosion from one-hot encoding and reducing target leakage.

### Key Hyperparameters
```python
CatBoostClassifier(
    iterations=328,           # Validation run; final model refit at best_iteration=279
    learning_rate=0.03,
    depth=8,
    eval_metric="F1",
    loss_function="Logloss",
    class_weights=[1, 4],     # Compensates for ~3.73:1 class imbalance
    random_state=42
)