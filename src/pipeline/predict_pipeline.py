import os
import sys
import json

import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object, get_ticker_artifacts_dir


class PredictPipeline:
    """
    Inference-time class. Notice it does NOT retrain anything —
    it just loads the artifacts that train_pipeline already produced
    (model.pkl, scaler.pkl, preprocessor_info.json) for a SPECIFIC
    ticker's folder, and reuses them.

    This mirrors how a real backend/API endpoint would work: training
    happens offline/periodically per stock, prediction happens live and
    must be fast — so it should never re-fit anything.
    """

    def __init__(self, ticker="RELIANCE.NS"):
        self.ticker = ticker
        base_dir = get_ticker_artifacts_dir(ticker)
        self.model_path = os.path.join(base_dir, "model.pkl")
        self.scaler_path = os.path.join(base_dir, "scaler.pkl")
        self.preprocessor_info_path = os.path.join(base_dir, "preprocessor_info.json")

    def predict(self, features_df: pd.DataFrame):
        try:
            model = load_object(self.model_path)
            scaler = load_object(self.scaler_path)

            with open(self.preprocessor_info_path, "r") as f:
                preprocessing_info = json.load(f)

            expected_features = preprocessing_info["features"]

            # Guard rail: fail loudly (not silently) if incoming
            # data doesn't match what the model was trained on.
            missing = set(expected_features) - set(features_df.columns)
            if missing:
                raise ValueError(f"Missing required features: {missing}")

            features_df = features_df[expected_features]

            # Only scale if this particular saved model actually
            # needs scaled input (Logistic Regression / KNN / SVM).
            model_name = type(model).__name__
            scale_needed_models = {"LogisticRegression", "KNeighborsClassifier", "SVC"}

            if model_name in scale_needed_models:
                features_scaled = scaler.transform(features_df)
                prediction = model.predict(features_scaled)
                probability = (
                    model.predict_proba(features_scaled)[:, 1]
                    if hasattr(model, "predict_proba")
                    else None
                )
            else:
                prediction = model.predict(features_df)
                probability = (
                    model.predict_proba(features_df)[:, 1]
                    if hasattr(model, "predict_proba")
                    else None
                )

            return prediction, probability

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:
    """
    Helper to turn a single "row" of raw input (e.g. from a web form
    or API request) into the DataFrame shape the model expects.
    In this project the features come from feature engineering,
    so in practice you'd feed this a single already-engineered row.
    """

    def __init__(self, feature_dict: dict):
        self.feature_dict = feature_dict

    def get_data_as_dataframe(self):
        try:
            return pd.DataFrame([self.feature_dict])
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Example: predict on the last row of the processed dataset
    processed_path = os.path.join("artifacts", "processed_data.csv")
    df = pd.read_csv(processed_path)

    if "Date" in df.columns:
        df = df.drop(columns=["Date"])
    df = df.drop(columns=["Target"])

    last_row = df.iloc[[-1]]

    pipeline = PredictPipeline()
    prediction, probability = pipeline.predict(last_row)

    print("Prediction (1 = price up next day):", prediction[0])
    if probability is not None:
        print("Probability of UP:", round(probability[0], 4))
