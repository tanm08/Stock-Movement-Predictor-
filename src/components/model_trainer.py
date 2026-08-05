import os
import sys
import json
from dataclasses import dataclass, field

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models, get_ticker_artifacts_dir


@dataclass
class ModelTrainerConfig:
    ticker: str
    trained_model_file_path: str = field(init=False)
    scaler_file_path: str = field(init=False)
    model_report_file_path: str = field(init=False)

    def __post_init__(self):
        base_dir = get_ticker_artifacts_dir(self.ticker)
        self.trained_model_file_path = os.path.join(base_dir, "model.pkl")
        self.scaler_file_path = os.path.join(base_dir, "scaler.pkl")
        self.model_report_file_path = os.path.join(base_dir, "model_report.json")


class ModelTrainer:
    def __init__(self, ticker="RELIANCE.NS"):
        self.ticker = ticker
        self.model_trainer_config = ModelTrainerConfig(ticker=ticker)

    def initiate_model_trainer(self, processed_data_path):
        try:
            logging.info("Model Training Started")

            df = pd.read_csv(processed_data_path)

            if "Date" in df.columns:
                df.drop(columns=["Date"], inplace=True)

            X = df.drop(columns=["Target"])
            y = df["Target"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=42, shuffle=False
            )

            # ---------------- Baseline model ----------------
            # ALWAYS compare against a trivial baseline. If your
            # "smart" model can't beat this, it isn't adding value.
            # strategy="most_frequent" -> always predicts the majority class
            baseline = DummyClassifier(strategy="most_frequent")
            baseline.fit(X_train, y_train)
            baseline_pred = baseline.predict(X_test)

            from sklearn.metrics import accuracy_score, roc_auc_score
            baseline_accuracy = round(accuracy_score(y_test, baseline_pred), 4)

            logging.info(f"Baseline (majority class) Accuracy: {baseline_accuracy}")

            # ---------------- Candidate models ----------------
            models = {
                "Logistic Regression": LogisticRegression(
                    class_weight="balanced", max_iter=1000
                ),
                "KNN": KNeighborsClassifier(),
                "SVM": SVC(probability=True, class_weight="balanced"),
                "Decision Tree": DecisionTreeClassifier(
                    random_state=42, class_weight="balanced"
                ),
                "Random Forest": RandomForestClassifier(
                    random_state=42, class_weight="balanced"
                ),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42),
                "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
            }

            report, trained_models, scaler = evaluate_models(
                X_train, y_train, X_test, y_test, models
            )

            # Add baseline into the report so it's documented
            # alongside every real model, not a side calculation.
            report["Baseline (Majority Class)"] = {
                "Accuracy": baseline_accuracy,
                "Precision": None,
                "Recall": None,
                "F1 Score": None,
                "ROC-AUC": None,
            }

            BEST_METRIC = "ROC-AUC"
            real_models_report = {k: v for k, v in report.items() if k in trained_models}

            best_model_name = max(
                real_models_report,
                key=lambda m: real_models_report[m][BEST_METRIC]
                if real_models_report[m][BEST_METRIC] is not None
                else -1,
            )
            best_model = trained_models[best_model_name]
            best_model_score = real_models_report[best_model_name][BEST_METRIC]

            logging.info(f"Best Model : {best_model_name} | {BEST_METRIC} : {best_model_score}")
            logging.info(f"Beats baseline? {best_model_score is not None and best_model_score > 0.5}")

            save_object(self.model_trainer_config.trained_model_file_path, best_model)
            save_object(self.model_trainer_config.scaler_file_path, scaler)

            with open(self.model_trainer_config.model_report_file_path, "w") as f:
                json.dump(report, f, indent=4)

            return best_model_name, best_model_score, report

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion
    from src.components.data_transformation import DataTransformation

    data_ingestion = DataIngestion()
    train_path, test_path = data_ingestion.initiate_data_ingestion()

    data_transformation = DataTransformation()
    processed_data_path = data_transformation.initiate_data_transformation(train_path, test_path)

    model_trainer = ModelTrainer()
    best_model_name, best_score, report = model_trainer.initiate_model_trainer(processed_data_path)

    print("\nBEST MODEL:", best_model_name, "| ROC-AUC:", best_score)
    for model_name, metrics in report.items():
        print(f"\n{model_name}")
        for metric, value in metrics.items():
            print(f"{metric:<12}: {value}")
