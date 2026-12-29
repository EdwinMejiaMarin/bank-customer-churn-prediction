# Bank Customer Churn Prediction

**English** | [Espa?ol](README.es.md)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-AA4A44)
![SHAP](https://img.shields.io/badge/SHAP-Interpretability-8CAAE6)

![Cross-validated ROC-AUC by model](images/model_comparison.png)

A machine learning case study on **10,000 retail-banking customers** that identifies who is likely to leave, quantifies the main churn drivers and translates them into retention actions. The project compares six classifiers — including **XGBoost** — with stratified cross-validation, evaluates the best model on a holdout set and explains its predictions with SHAP.

---

## Business problem & KPIs

The bank loses **20.37% of its customers** to churn. Retention campaigns are expensive, so the analysis focuses on:

- **Ranking risk:** ROC-AUC — can the model separate churners from stayers?
- **Actionable targeting:** precision and recall at the operating threshold, so the retention team knows how many customers to contact and how many churners it catches.
- **Explainability:** which customer segments concentrate risk, in order to design specific offers.

---

## Results at a glance

| Item | Result |
|---|---|
| Dataset | 10,000 customers, 12 columns, 20.37% churn |
| Best model (5-fold CV) | **Gradient Boosting — ROC-AUC 0.865** (std 0.010) |
| XGBoost (5-fold CV) | ROC-AUC 0.843 (std 0.013) — benchmarked, not best |
| Holdout ROC-AUC | **0.871** |
| Holdout accuracy | 0.869 |
| Holdout precision / recall / F1 | 0.788 / 0.484 / 0.600 |
| Baseline reference | Majority class gets 79.6% accuracy but **0% churn recall**; random ranking has ROC-AUC 0.50 |
| Top model drivers | `age` (0.365), `products_number` (0.284), `active_member` (0.061), `balance` (0.053), `country_Germany` (0.052) |

The default 0.5 threshold catches about **48% of holdout churners** with 78.8% precision. Since the dataset has no revenue or campaign-cost columns, the model is a **triage tool**: lowering the threshold increases recall at the cost of more false positives and can be tuned to the retention team's capacity.

---

## What drives churn

| Segment | Churn rate | Takeaway |
|---|---:|---|
| 2 products | **7.6%** | Most stable relationship — protect it |
| 1 product | 27.7% | Cross-sell opportunity |
| 3 products | 82.7% | Highest-risk group; review the product/relationship model |
| 4 products | 100% | Small segment — verify before acting on it |
| Age | 44.8 avg vs 37.4 | Older customers churn more |
| Germany | 32.4% vs ~16% in France/Spain | Market-specific retention gap |
| Inactive member | 26.9% vs 14.3% active | Re-activation is a direct lever |
| Female | 25.1% vs 16.5% male | Model correlation; audit for fairness before use |
| Balance | 91,108 vs 72,745 | Higher balances are higher risk |

![Feature importance](images/feature_importance.png)

![SHAP summary plot](images/shap_summary.png)

*SHAP summary: each point is a customer; points to the right push the prediction toward churn. Red = high feature value, blue = low. The model is dominated by age and number of products, followed by active status and balance.*

---

## Recommendations

1. **Prioritise 3–4 product customers** for relationship review — this is the strongest signal, but validate the 100% rate on a larger sample before designing offers.
2. **Re-activate inactive customers** with a low-cost campaign; they churn at nearly twice the rate of active members.
3. **Localise retention in Germany** and investigate why churn is roughly double France/Spain.
4. **Cross-sell a second product** to one-product customers and protect the two-product relationship.
5. **Tune the decision threshold** with the retention team's budget, and track precision/recall by segment. Do not use gender or country as standalone decision rules without a fairness review.

---

## Limitations & next steps

- The data is a **single static snapshot** of 10,000 customers: no transaction history, tenure events or campaign responses. Results are associations, not causal effects.
- The holdout **recall (0.48)** means more than half of churners are missed at the default threshold; the 3–4 product segments are likely small, so their 100% churn rate needs validation.
- Next steps: probability calibration, cost-sensitive threshold selection, repeated stratified CV, fairness audit (gender/country), monitoring for drift, a retention A/B test and a small scoring API or batch job.

---

## Dataset & method

- **File:** `Customer_data.csv` (10,000 rows; no relevant nulls or duplicates).
- **Target:** `churn` (1 = leaves, 0 = stays).
- **Feature engineering:** `balance_per_product`, `salary_balance_ratio`, `age_group`, `tenure_bucket`, `high_balance`.
- **Preprocessing:** median/mode imputation, standard scaling and one-hot encoding inside a scikit-learn `ColumnTransformer` + `Pipeline`.
- **Validation:** stratified 80/20 train-test split (`random_state=42`) and 5-fold stratified cross-validation on the training set. Models: Logistic Regression, Random Forest, Gradient Boosting, AdaBoost, SVC and XGBoost.

### Cross-validation ROC-AUC

| Model | Mean ROC-AUC | Std |
|---|---:|---:|
| Logistic Regression | 0.7878 | 0.0245 |
| Random Forest | 0.8476 | 0.0158 |
| **Gradient Boosting** | **0.8650** | **0.0096** |
| AdaBoost | 0.8432 | 0.0131 |
| XGBoost | 0.8428 | 0.0133 |
| SVC | 0.8348 | 0.0077 |

---

## Repository structure

```text
bank-customer-churn-prediction/
├── Analysis.ipynb               # EDA, feature engineering, models, SHAP
├── Customer_data.csv            # 10,000-customer dataset
├── best_model_pipeline.pkl      # Trained preprocessing + Gradient Boosting pipeline
├── images/
│   ├── model_comparison.png
│   ├── feature_importance.png
│   └── shap_summary.png
├── requirements.txt
└── README.md
```

## How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook Analysis.ipynb
```

Run the notebook from the project root; paths are relative. The final cells retrain and save `best_model_pipeline.pkl` and score a new customer.

```python
import joblib
import pandas as pd

model = joblib.load("best_model_pipeline.pkl")
# X_new must contain the same raw input columns used by the pipeline
# (without customer_id and churn)
```

## Stack

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost · SHAP · joblib · Jupyter Notebook

## Author

**Edwin Mejía** — [@EdwinMejiaMarin](https://github.com/EdwinMejiaMarin) · [LinkedIn](https://www.linkedin.com/in/edwin-andres-mejia-marin-6a3646368/)
