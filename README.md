# insurance-claims-ml

Predicting a driver's annual car-insurance claim cost (`annual_claim_cost`, ILS) for the coming policy year,
using only information known before the policy is signed.

## Files

| File | Content |
|---|---|
| `notebook.ipynb` | Full analysis: exploration, `prepare_data`, feature engineering, models with 10-fold CV, complexity curve, error analysis, fairness analysis, final models |
| `model.pkl` | Trained **Elastic Net** pipeline (with pairwise interactions), as required by the assignment |
| `best_model.pkl` | Our lowest-RMSE model: a blend of a Poisson GLM (0.8) and gradient boosting (0.2) |
| `requirements.txt` | Python packages and versions |

## Setup

Requires Python 3.10+ (developed on 3.14).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place `dataset.csv` in the project root (it is not committed to the repository).

## Running

Open `notebook.ipynb` and run all cells (about 15 minutes on an 8-core laptop; most of the time is the nested
cross-validation of the Elastic Net). Running it writes `model.pkl` and `best_model.pkl`.

To score new drivers, define `prepare_data` by running the notebook (sections 1–3), then:

```python
import joblib, pandas as pd
df_test = pd.read_csv("new_drivers.csv")          # same columns as dataset.csv, target not needed
X = prepare_data(df_test)
y_pred = joblib.load("model.pkl").predict(X)
```

## Model summary

- **Features:** 22 pre-policy fields, plus 9 engineered features: missing-value indicators, experience ratio, claims
  per licence year, night km, young × engine power, age bands, and log transforms. Leakage fields (`current_premium`,
  `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`) and IDs are excluded.
- **Validation:** 80/20 train/test split. Model selection uses 10-fold CV on the 80% only, with hyper-parameters
  tuned by nested `GridSearchCV`. All preprocessing is inside the scikit-learn `Pipeline`.
- **Results (10-fold CV RMSE on the training part / RMSE on the 20% test set):**

  | Model | CV RMSE | Test RMSE |
  |---|---|---|
  | Constant (mean) | 7,665 | 7,080 |
  | Elastic Net, main effects | 6,779 | 6,260 |
  | Random Forest (`min_samples_leaf=20`) | 6,604 | 6,096 |
  | Elastic Net + interactions (`model.pkl`) | 6,542 | 6,026 |
  | Poisson GLM + gradient boosting (`best_model.pkl`) | 6,409 | 5,997 |
