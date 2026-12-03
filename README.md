# Predict Customer Churn

Project **Predict Customer Churn with Clean Code** for the Udacity Machine Learning DevOps Engineer Nanodegree (`nd0821`).

---

## Repository Platform

- **Repository platform:** GitHub
- **Repository URL:** `https://github.com/alokproc/predict-customer-churn`

---

## Project Description

This project refactors an exploratory credit-card customer churn notebook into a modular, PEP 8-compliant, tested Python machine learning pipeline.

- **Problem solved:** Predicts which bank credit-card customers are likely to attrit (`Churn = 1`) versus remain (`Churn = 0`) so retention teams can intervene proactively.
- **ML pipeline workflow:** Loads raw customer records, performs automated exploratory data analysis (EDA) with saved plots, encodes categorical features using target mean response, splits into 70%/30% train/test sets, trains and tunes classification models, saves serialized model artifacts, and exports evaluation plots.
- **Models used:**
  - `RandomForestClassifier` (tuned with 3-fold `RandomizedSearchCV` over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, and `criterion`)
  - `LogisticRegression` wrapped in a `StandardScaler` `Pipeline` (`max_iter=3000`)

---

## Files and Data Description

### Main Files

- `constants.py` — Centralizes file paths, column lists, plot filenames, train/test split settings, and model hyperparameters.
- `churn_library.py` — Production ML pipeline containing `import_data`, `perform_eda`, `encoder_helper`, `perform_feature_engineering`, `classification_report_image`, `feature_importance_plot`, and `train_models`, with stage-by-stage `INFO`/`ERROR` logging to `logs/churn_library.log`.
- `churn_script_logging_and_tests.py` — Unit tests for all five core pipeline functions with `INFO` and `ERROR` logging written to `logs/churn_library.log`.
- `churn_notebook.ipynb` — Original exploratory data science notebook refactored into `churn_library.py`.
- `requirements.txt` — Pinned Python dependencies for reproducible installation.

### Data

- `data/bank_data.csv` — Credit-card customer dataset containing `10,127` rows and `22` columns, including demographic and transaction attributes (`Customer_Age`, `Gender`, `Education_Level`, `Marital_Status`, `Income_Category`, `Card_Category`, `Total_Trans_Amt`, `Total_Trans_Ct`, etc.) and the `Attrition_Flag` column mapped to binary target `Churn` (`0` = Existing Customer, `1` = Attrited Customer).

### Output Directories

After running the pipeline and tests, outputs are saved to:

- EDA plots: `images/eda/`
- Model evaluation plots: `images/results/`
- Serialized models: `models/`
- Execution and test logs: `logs/churn_library.log`

---

## Dependencies and Installation

Install the required Python packages into a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core libraries: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `shap`, `pylint`, `autopep8`.

---

## Running the Files

### 1. Run the Pipeline

```bash
python churn_library.py
```

Loads `data/bank_data.csv`, generates all EDA plots in `images/eda/`, mean-encodes categorical columns, splits the data (`70%` train / `30%` test), trains both models, exports `models/rfc_model.pkl` and `models/logistic_model.pkl`, saves ROC, classification report, and feature importance images to `images/results/`, and writes pipeline execution logs to `logs/churn_library.log`.

### 2. Run Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

Executes unit tests for `import_data`, `perform_eda`, `encoder_helper`, `perform_feature_engineering`, and `train_models`, verifying non-empty outputs and created artifacts while logging `INFO` and `ERROR` records to `logs/churn_library.log`.

### 3. Code Quality Verification

```bash
autopep8 --in-place --aggressive --aggressive constants.py churn_library.py churn_script_logging_and_tests.py
pylint constants.py churn_library.py churn_script_logging_and_tests.py
```

---

## Expected Outputs

- **Models (`models/`):**
  - `models/rfc_model.pkl`
  - `models/logistic_model.pkl`
- **EDA Images (`images/eda/`):**
  - `images/eda/churn_distribution.png` (univariate categorical/binary plot)
  - `images/eda/customer_age_distribution.png` (univariate quantitative plot)
  - `images/eda/marital_status_distribution.png` (univariate categorical plot)
  - `images/eda/total_transaction_distribution.png` (univariate quantitative density plot)
  - `images/eda/heatmap.png` (bivariate correlation heatmap)
- **Model Evaluation Images (`images/results/`):**
  - `images/results/roc_curve_result.png` (ROC curves: Random Forest AUC `0.99`, Logistic Regression AUC `0.92`)
  - `images/results/rf_results.png` (Random Forest train/test classification report)
  - `images/results/logistic_results.png` (Logistic Regression train/test classification report)
  - `images/results/feature_importance.png` (Random Forest feature importance plot)
- **Logs (`logs/`):**
  - `logs/churn_library.log` (`INFO` / `ERROR` pipeline and test execution log)

---

## Notes

- Matplotlib runs with `QT_QPA_PLATFORM=offscreen` and the `Agg` backend so plots render cleanly in headless environments.
- All categorical columns in `constants.CAT_COLUMNS` are encoded via a single extensible loop in `encoder_helper`.
- `pylint` passes at `10.00/10` with zero errors across `constants.py`, `churn_library.py`, and `churn_script_logging_and_tests.py`.
