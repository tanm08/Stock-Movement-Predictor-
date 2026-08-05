import os
import sys
import pickle
import re

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.exception import CustomException
from src.logger import logging


# Distance/gradient based models need scaled features.
# Tree based models don't (they split on raw thresholds),
# so we keep their input untouched.
SCALE_SENSITIVE_MODELS = {"Logistic Regression", "KNN", "SVM"}


def sanitize_ticker(ticker: str) -> str:
    """
    Ticker symbols like 'RELIANCE.NS' or 'BRK-B' contain characters
    that are awkward/unsafe as folder names on some systems. This
    converts them to a safe folder-name form, e.g. 'RELIANCE.NS' ->
    'RELIANCE_NS'. Used to give every tracked stock its own isolated
    artifacts directory: artifacts/<safe_ticker>/...
    """
    return re.sub(r"[^A-Za-z0-9_-]", "_", ticker.upper())


def get_ticker_artifacts_dir(ticker: str) -> str:
    return os.path.join("artifacts", sanitize_ticker(ticker))


def save_object(file_path, obj):
    """Generic pickle saver — used for model, scaler, encoders, etc."""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)

        logging.info(f"Object saved successfully at {file_path}")

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """Generic pickle loader — used in predict_pipeline.py at inference time."""
    try:
        with open(file_path, "rb") as file_obj:
            logging.info(f"Object loaded successfully from {file_path}")
            return pickle.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, X_test, y_test, models):
    """
    Trains every model in `models`, evaluates on the test set,
    and returns:
        report          -> dict of metrics per model
        trained_models  -> dict of fitted model objects
        scaler          -> the StandardScaler fitted on X_train
                           (needed later at inference time)

    Scaling is fit ONLY on X_train to avoid leaking test-set
    statistics into training (a subtle but common leakage bug).
    """
    try:
        report = {}
        trained_models = {}

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        logging.info("Model Evaluation Started")

        for model_name, model in models.items():
            logging.info(f"Training {model_name}")

            use_scaled = model_name in SCALE_SENSITIVE_MODELS
            train_X = X_train_scaled if use_scaled else X_train
            test_X = X_test_scaled if use_scaled else X_test

            model.fit(train_X, y_train)
            trained_models[model_name] = model

            y_pred = model.predict(test_X)

            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(test_X)[:, 1]
                roc_auc = roc_auc_score(y_test, y_prob)
            else:
                roc_auc = None

            report[model_name] = {
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1 Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "ROC-AUC": round(roc_auc, 4) if roc_auc is not None else None,
            }

            logging.info(f"{model_name} Training Completed")

        logging.info("Model Evaluation Completed")
        return report, trained_models, scaler

    except Exception as e:
        raise CustomException(e, sys)
