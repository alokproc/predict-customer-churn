"""
Module holding shared constants and configuration values for the churn
prediction pipeline and test suite.

Author: alokproc
Date: 2026-12-03
"""

import os

DATA_PATH = "./data/bank_data.csv"
EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")

RFC_MODEL_PATH = os.path.join(MODELS_DIR, "rfc_model.pkl")
LR_MODEL_PATH = os.path.join(MODELS_DIR, "logistic_model.pkl")

RESPONSE_COL = "Churn"
ATTRITION_COL = "Attrition_Flag"
EXISTING_CUSTOMER_LABEL = "Existing Customer"

CAT_COLUMNS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]

KEEP_COLUMNS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
    "Gender_Churn",
    "Education_Level_Churn",
    "Marital_Status_Churn",
    "Income_Category_Churn",
    "Card_Category_Churn",
]

EDA_PLOT_FILES = [
    "churn_distribution.png",
    "customer_age_distribution.png",
    "marital_status_distribution.png",
    "total_transaction_distribution.png",
    "heatmap.png",
]

RESULT_PLOT_FILES = [
    "roc_curve_result.png",
    "rf_results.png",
    "logistic_results.png",
    "feature_importance.png",
]

TEST_SIZE = 0.3
RANDOM_STATE = 42
LR_MAX_ITER = 3000

RF_PARAM_GRID = {
    "n_estimators": [200, 300],
    "max_features": ["sqrt"],
    "max_depth": [5, 8, 10],
    "min_samples_split": [5, 10],
    "min_samples_leaf": [2, 4],
    "criterion": ["gini"],
}
RF_N_ITER = 12
RF_CV_FOLDS = 3
