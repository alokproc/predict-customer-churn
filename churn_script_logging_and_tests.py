"""
Unit tests and logging script for churn_library.py verifying data loading,
EDA plot generation, categorical encoding, feature engineering, and model
training artifacts.

Author: alokproc
Date: 2026-12-03
"""

import logging
import os

import churn_library as cls
import constants

os.makedirs(constants.LOGS_DIR, exist_ok=True)
logging.basicConfig(
    filename=constants.LOG_FILE,
    level=logging.INFO,
    filemode="w",
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def test_import(import_data):
    """
    Test data import function and verify non-empty DataFrame shape.

    input:
            import_data: callable that loads CSV into a DataFrame
    output:
            None
    """
    try:
        df = import_data(constants.DATA_PATH)
        logging.info("Testing import_data: SUCCESS - CSV file loaded")
    except FileNotFoundError as err:
        logging.error("Testing import_data: ERROR - The file was not found")
        raise err

    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0
        logging.info(
            "Testing import_data shape assertion: SUCCESS - shape=%s",
            df.shape,
        )
    except AssertionError as err:
        logging.error(
            "Testing import_data: ERROR - DataFrame does not have rows/columns"
        )
        raise err


def test_eda(perform_eda):
    """
    Test perform_eda function and verify expected EDA plots are saved.

    input:
            perform_eda: callable that performs EDA and saves plots
    output:
            None
    """
    try:
        df = cls.import_data(constants.DATA_PATH)
        perform_eda(df)
        for filename in constants.EDA_PLOT_FILES:
            plot_path = os.path.join(constants.EDA_DIR, filename)
            assert os.path.isfile(plot_path)
            assert os.path.getsize(plot_path) > 0
        logging.info("Testing perform_eda: SUCCESS - all EDA plots created")
    except Exception as err:
        logging.error("Testing perform_eda: ERROR - %s", err)
        raise err


def test_encoder_helper(encoder_helper):
    """
    Test encoder_helper function and verify encoded categorical columns exist.

    input:
            encoder_helper: callable that encodes categorical columns
    output:
            None
    """
    try:
        df = cls.import_data(constants.DATA_PATH)
        encoded_df = encoder_helper(
            df, constants.CAT_COLUMNS, constants.RESPONSE_COL
        )
        for col in constants.CAT_COLUMNS:
            encoded_col = f"{col}_{constants.RESPONSE_COL}"
            assert encoded_col in encoded_df.columns
            assert not encoded_df[encoded_col].isna().any()
        logging.info(
            "Testing encoder_helper: SUCCESS - encoded %d categorical columns",
            len(constants.CAT_COLUMNS),
        )
    except Exception as err:
        logging.error("Testing encoder_helper: ERROR - %s", err)
        raise err


def test_perform_feature_engineering(perform_feature_engineering):
    """
    Test perform_feature_engineering function and verify split shapes.

    input:
            perform_feature_engineering: callable that splits features/target
    output:
            None
    """
    try:
        df = cls.import_data(constants.DATA_PATH)
        encoded_df = cls.encoder_helper(
            df, constants.CAT_COLUMNS, constants.RESPONSE_COL
        )
        x_train, x_test, y_train, y_test = perform_feature_engineering(
            encoded_df, constants.RESPONSE_COL
        )
        assert x_train.shape[0] > 0
        assert x_test.shape[0] > 0
        assert x_train.shape[1] == len(constants.KEEP_COLUMNS)
        assert x_test.shape[1] == len(constants.KEEP_COLUMNS)
        assert len(y_train) == x_train.shape[0]
        assert len(y_test) == x_test.shape[0]
        logging.info(
            "Testing perform_feature_engineering: SUCCESS - train=%d, test=%d",
            x_train.shape[0],
            x_test.shape[0],
        )
    except Exception as err:
        logging.error("Testing perform_feature_engineering: ERROR - %s", err)
        raise err


def test_train_models(train_models):
    """
    Test train_models function and verify saved models and result plots exist.

    input:
            train_models: callable that trains models and saves artifacts
    output:
            None
    """
    try:
        df = cls.import_data(constants.DATA_PATH)
        encoded_df = cls.encoder_helper(
            df, constants.CAT_COLUMNS, constants.RESPONSE_COL
        )
        x_train, x_test, y_train, y_test = cls.perform_feature_engineering(
            encoded_df, constants.RESPONSE_COL
        )
        train_models(x_train, x_test, y_train, y_test)

        assert os.path.isfile(constants.RFC_MODEL_PATH)
        assert os.path.getsize(constants.RFC_MODEL_PATH) > 0
        assert os.path.isfile(constants.LR_MODEL_PATH)
        assert os.path.getsize(constants.LR_MODEL_PATH) > 0

        for filename in constants.RESULT_PLOT_FILES:
            result_path = os.path.join(constants.RESULTS_DIR, filename)
            assert os.path.isfile(result_path)
            assert os.path.getsize(result_path) > 0

        logging.info(
            "Testing train_models: SUCCESS - models and result images saved"
        )
    except Exception as err:
        logging.error("Testing train_models: ERROR - %s", err)
        raise err


if __name__ == "__main__":
    os.makedirs(constants.LOGS_DIR, exist_ok=True)
    test_import(cls.import_data)
    test_eda(cls.perform_eda)
    test_encoder_helper(cls.encoder_helper)
    test_perform_feature_engineering(cls.perform_feature_engineering)
    test_train_models(cls.train_models)
    print("Tests completed. Check logs for details.")
