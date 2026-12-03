"""
Customer churn prediction library refactoring exploratory notebook logic into
modular, PEP 8-compliant production functions for data loading, EDA, feature
engineering, model training, evaluation, and artifact persistence.

Author: alokproc
Date: 2026-12-03
"""

import logging
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import constants

sns.set_theme()


def configure_logging():
    """
    Ensure logs directory exists and configure file logging to churn_library.log.

    input:
            None
    output:
            None
    """
    os.makedirs(constants.LOGS_DIR, exist_ok=True)
    logging.basicConfig(
        filename=constants.LOG_FILE,
        level=logging.INFO,
        filemode="w",
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


configure_logging()
logger = logging.getLogger(__name__)


def create_output_directories():
    """
    Create output directories used by the project and configure headless plotting.

    input:
            None
    output:
            None
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    plt.switch_backend("Agg")
    for directory in (
        constants.EDA_DIR,
        constants.RESULTS_DIR,
        constants.MODELS_DIR,
        constants.LOGS_DIR,
    ):
        os.makedirs(directory, exist_ok=True)
    logger.info(
        "Configured offscreen matplotlib backend and verified output directories"
    )


def import_data(pth):
    """
    Return a dataframe for the CSV file found at pth.

    input:
            pth: path to the input CSV file
    output:
            df: pandas DataFrame loaded from pth
    """
    logger.info("Importing dataset from %s", pth)
    try:
        df = pd.read_csv(pth)
    except FileNotFoundError:
        logger.error("Dataset file not found at path: %s", pth)
        raise
    except pd.errors.EmptyDataError:
        logger.error("Dataset file at %s is empty", pth)
        raise
    if df.empty:
        logger.error("Loaded DataFrame from %s has 0 rows", pth)
        raise ValueError(f"Loaded DataFrame from {pth} is empty")
    logger.info("Successfully loaded dataset with shape %s", df.shape)
    return df


def _add_churn_column(df):
    """
    Create the binary Churn target column if it is not already present.

    input:
            df: pandas DataFrame containing Attrition_Flag
    output:
            df: pandas DataFrame with binary Churn column
    """
    if constants.RESPONSE_COL not in df.columns:
        df[constants.RESPONSE_COL] = df[constants.ATTRITION_COL].apply(
            lambda val: 0 if val == constants.EXISTING_CUSTOMER_LABEL else 1
        )
    return df


def perform_eda(df):
    """
    Perform exploratory data analysis on df and save plots into images/eda.

    input:
            df: pandas DataFrame
    output:
            None
    """
    logger.info("Starting EDA on DataFrame with shape %s", df.shape)
    create_output_directories()
    try:
        eda_df = _add_churn_column(df.copy())

        plt.figure(figsize=(12, 6))
        eda_df[constants.RESPONSE_COL].hist()
        plt.title("Customer Churn Distribution")
        plt.xlabel("Churn (0 = Existing, 1 = Attrited)")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                constants.EDA_DIR,
                "churn_distribution.png"))
        plt.close()

        plt.figure(figsize=(12, 6))
        eda_df["Customer_Age"].hist()
        plt.title("Customer Age Distribution")
        plt.xlabel("Age")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                constants.EDA_DIR,
                "customer_age_distribution.png"))
        plt.close()

        plt.figure(figsize=(12, 6))
        eda_df["Marital_Status"].value_counts(normalize=True).plot(kind="bar")
        plt.title("Marital Status Proportions")
        plt.xlabel("Marital Status")
        plt.ylabel("Proportion")
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                constants.EDA_DIR,
                "marital_status_distribution.png"))
        plt.close()

        plt.figure(figsize=(12, 6))
        sns.histplot(eda_df["Total_Trans_Ct"], stat="density", kde=True)
        plt.title("Total Transaction Count Density")
        plt.xlabel("Total Transaction Count")
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                constants.EDA_DIR,
                "total_transaction_distribution.png"))
        plt.close()

        plt.figure(figsize=(16, 10))
        corr = eda_df.select_dtypes(include="number").corr()
        sns.heatmap(corr, annot=False, cmap="Dark2_r", linewidths=2)
        plt.title("Feature Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(os.path.join(constants.EDA_DIR, "heatmap.png"))
        plt.close()
    except (KeyError, ValueError, OSError) as err:
        logger.error("Failed during EDA plot generation: %s", err)
        raise
    logger.info(
        "Completed EDA and saved %d plots to %s",
        len(constants.EDA_PLOT_FILES),
        constants.EDA_DIR,
    )


def encoder_helper(df, category_lst, response):
    """
    Encode categorical columns using target mean response per category.

    input:
            df: pandas DataFrame
            category_lst: list of categorical column names to encode
            response: target response column name
    output:
            df: pandas DataFrame with added <col>_<response> encoded columns
    """
    logger.info(
        "Encoding %d categorical columns for response '%s'",
        len(category_lst),
        response,
    )
    try:
        encoded_df = _add_churn_column(df.copy())
        for col in category_lst:
            mean_map = encoded_df.groupby(col)[response].mean()
            encoded_df[f"{col}_{response}"] = encoded_df[col].map(mean_map)
    except KeyError as err:
        logger.error("Missing column during categorical encoding: %s", err)
        raise
    logger.info(
        "Completed encoding categorical columns: %s",
        ", ".join(f"{col}_{response}" for col in category_lst),
    )
    return encoded_df


def perform_feature_engineering(df, response):
    """
    Select model features and split dataset into training and test sets.

    input:
            df: pandas DataFrame with encoded categorical columns
            response: target response column name
    output:
            x_train, x_test, y_train, y_test: split feature and target datasets
    """
    logger.info(
        "Starting feature engineering with %d features (test_size=%.2f)",
        len(constants.KEEP_COLUMNS),
        constants.TEST_SIZE,
    )
    try:
        y = df[response]
        x_data = df[constants.KEEP_COLUMNS].copy()
    except KeyError as err:
        logger.error(
            "Missing expected column during feature engineering: %s", err
        )
        raise
    x_train, x_test, y_train, y_test = train_test_split(
        x_data,
        y,
        test_size=constants.TEST_SIZE,
        random_state=constants.RANDOM_STATE,
    )
    logger.info(
        "Completed train/test split: x_train=%s, x_test=%s",
        x_train.shape,
        x_test.shape,
    )
    return x_train, x_test, y_train, y_test


def _save_classification_report_image(
    model_label, labels, predictions, output_path
):
    """
    Render and save train and test classification reports for a single model.

    input:
            model_label: display name of the model
            labels: tuple of (y_train, y_test)
            predictions: tuple of (y_train_preds, y_test_preds)
            output_path: file path for the saved PNG image
    output:
            None
    """
    y_train, y_test = labels
    y_train_preds, y_test_preds = predictions
    plt.figure(figsize=(7, 6))
    plt.text(
        0.01,
        0.95,
        f"{model_label} Train",
        {"fontsize": 10, "fontweight": "bold"},
        fontproperties="monospace",
        va="top",
    )
    plt.text(
        0.01,
        0.88,
        str(classification_report(y_train, y_train_preds)),
        {"fontsize": 9},
        fontproperties="monospace",
        va="top",
    )
    plt.text(
        0.01,
        0.48,
        f"{model_label} Test",
        {"fontsize": 10, "fontweight": "bold"},
        fontproperties="monospace",
        va="top",
    )
    plt.text(
        0.01,
        0.41,
        str(classification_report(y_test, y_test_preds)),
        {"fontsize": 9},
        fontproperties="monospace",
        va="top",
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# pylint: disable=too-many-arguments,too-many-positional-arguments
def classification_report_image(
    y_train,
    y_test,
    y_train_preds_lr,
    y_train_preds_rf,
    y_test_preds_lr,
    y_test_preds_rf,
):
    """
    Generate and save classification report images for Logistic Regression and
    Random Forest models.

    input:
            y_train: training response values
            y_test: test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest
    output:
            None
    """
    logger.info("Generating classification report images")
    create_output_directories()
    try:
        _save_classification_report_image(
            "Random Forest",
            (y_train, y_test),
            (y_train_preds_rf, y_test_preds_rf),
            os.path.join(constants.RESULTS_DIR, "rf_results.png"),
        )
        _save_classification_report_image(
            "Logistic Regression",
            (y_train, y_test),
            (y_train_preds_lr, y_test_preds_lr),
            os.path.join(constants.RESULTS_DIR, "logistic_results.png"),
        )
    except (ValueError, OSError) as err:
        logger.error(
            "Failed to generate classification report images: %s", err)
        raise
    logger.info(
        "Saved classification report images to %s", constants.RESULTS_DIR
    )


def feature_importance_plot(model, x_data, output_pth):
    """
    Create and save a bar chart of feature importances from a tree-based model.

    input:
            model: fitted estimator exposing feature_importances_
            x_data: pandas DataFrame containing feature columns
            output_pth: file path where the plot image will be saved
    output:
            None
    """
    logger.info("Generating feature importance plot at %s", output_pth)
    create_output_directories()
    try:
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        names = [x_data.columns[i] for i in indices]

        plt.figure(figsize=(16, 7))
        plt.title("Feature Importance")
        plt.ylabel("Importance")
        plt.bar(range(x_data.shape[1]), importances[indices])
        plt.xticks(range(x_data.shape[1]), names, rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_pth)
        plt.close()
    except (AttributeError, IndexError, ValueError, OSError) as err:
        logger.error("Failed to save feature importance plot: %s", err)
        raise
    logger.info("Saved feature importance plot to %s", output_pth)


def _save_roc_curve_plot(lr_model, rf_model, x_test, y_test):
    """
    Plot and save combined ROC curves for Logistic Regression and Random Forest.

    input:
            lr_model: fitted logistic regression pipeline
            rf_model: fitted random forest classifier
            x_test: test feature DataFrame
            y_test: test target Series
    output:
            None
    """
    plt.figure(figsize=(12, 7))
    axis = plt.gca()
    RocCurveDisplay.from_estimator(
        rf_model,
        x_test,
        y_test,
        ax=axis,
        curve_kwargs={"alpha": 0.8},
        name="Random Forest",
    )
    RocCurveDisplay.from_estimator(
        lr_model,
        x_test,
        y_test,
        ax=axis,
        curve_kwargs={"alpha": 0.8},
        name="Logistic Regression",
    )
    plt.title("ROC Curves - Random Forest vs Logistic Regression")
    plt.tight_layout()
    plt.savefig(os.path.join(constants.RESULTS_DIR, "roc_curve_result.png"))
    plt.close()


def train_models(x_train, x_test, y_train, y_test):
    """
    Train Random Forest and Logistic Regression models, save model artifacts,
    and generate ROC, classification report, and feature importance images.

    input:
            x_train: training feature DataFrame
            x_test: testing feature DataFrame
            y_train: training target Series
            y_test: testing target Series
    output:
            None
    """
    logger.info(
        "Starting model training on train=%s, test=%s",
        x_train.shape,
        x_test.shape,
    )
    create_output_directories()

    rfc = RandomForestClassifier(random_state=constants.RANDOM_STATE)
    lrc = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=constants.LR_MAX_ITER)),
        ]
    )

    cv_rfc = RandomizedSearchCV(
        estimator=rfc,
        param_distributions=constants.RF_PARAM_GRID,
        n_iter=constants.RF_N_ITER,
        cv=constants.RF_CV_FOLDS,
        random_state=constants.RANDOM_STATE,
        n_jobs=-1,
        error_score="raise",
    )

    try:
        cv_rfc.fit(x_train, y_train)
        logger.info(
            "Random Forest grid search completed (best CV score=%.4f, params=%s)",
            cv_rfc.best_score_,
            cv_rfc.best_params_,
        )
        lrc.fit(x_train, y_train)
        logger.info("Logistic Regression pipeline fitting completed")
    except ValueError as err:
        logger.error("Model training failed: %s", err)
        raise

    best_rfc = cv_rfc.best_estimator_

    y_train_preds_rf = best_rfc.predict(x_train)
    y_test_preds_rf = best_rfc.predict(x_test)
    y_train_preds_lr = lrc.predict(x_train)
    y_test_preds_lr = lrc.predict(x_test)

    try:
        joblib.dump(best_rfc, constants.RFC_MODEL_PATH)
        joblib.dump(lrc, constants.LR_MODEL_PATH)
    except OSError as err:
        logger.error("Failed to save trained models: %s", err)
        raise
    logger.info(
        "Saved trained models to %s and %s",
        constants.RFC_MODEL_PATH,
        constants.LR_MODEL_PATH,
    )

    _save_roc_curve_plot(lrc, best_rfc, x_test, y_test)
    logger.info(
        "Saved ROC curve plot to %s",
        os.path.join(constants.RESULTS_DIR, "roc_curve_result.png"),
    )
    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf,
    )
    feature_importance_plot(
        best_rfc,
        x_test,
        os.path.join(constants.RESULTS_DIR, "feature_importance.png"),
    )
    logger.info("Completed model training and evaluation artifact generation")


if __name__ == "__main__":
    logger.info("Starting Customer Churn ML pipeline")
    create_output_directories()
    raw_df = import_data(constants.DATA_PATH)
    perform_eda(raw_df)
    encoded_data = encoder_helper(
        raw_df, constants.CAT_COLUMNS, constants.RESPONSE_COL
    )
    x_tr, x_te, y_tr, y_te = perform_feature_engineering(
        encoded_data, constants.RESPONSE_COL
    )
    train_models(x_tr, x_te, y_tr, y_te)
    logger.info("Customer Churn ML pipeline finished successfully")
