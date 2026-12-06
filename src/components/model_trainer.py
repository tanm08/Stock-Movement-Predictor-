import os
import sys
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
SCALE_SENSITIVE = {"Logistic Regression", "KNN", "SVM"}
CONFIDENCE_THRESHOLD = 0.55  # Sniper threshold (conviction >= 55% or <= 45%)


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join(ARTIFACTS_DIR, "model.pkl")
    scaler_file_path: str = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
    model_report_file_path: str = os.path.join(ARTIFACTS_DIR, "model_report.json")


class ModelTrainer:
    def __init__(self, confidence_threshold=CONFIDENCE_THRESHOLD):
        self.model_trainer_config = ModelTrainerConfig()
        self.confidence_threshold = confidence_threshold

    def initiate_model_trainer(self, processed_data_path):
        try:
            logging.info("Model Training Started (Sniper Evaluation Mode)")

            df = pd.read_csv(processed_data_path)

            cols_to_drop = [c for c in ["Date", "Raw_Close", "Forward_Swing_Return"] if c in df.columns]
            if cols_to_drop:
                df.drop(columns=cols_to_drop, inplace=True)

            X = df.drop(columns=["Target"])
            y = df["Target"].astype(int)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, shuffle=False
            )

            # Baseline model
            baseline = DummyClassifier(strategy="most_frequent")
            baseline.fit(X_train, y_train)
            baseline_pred = baseline.predict(X_test)
            baseline_accuracy = round(accuracy_score(y_test, baseline_pred), 4)

            # Feature Scaling
            scaler = StandardScaler()
            X_train_clean = pd.DataFrame(X_train).replace([float("inf"), float("-inf")], 0).fillna(0)
            X_test_clean = pd.DataFrame(X_test).replace([float("inf"), float("-inf")], 0).fillna(0)

            X_train_scaled = scaler.fit_transform(X_train_clean)
            X_test_scaled = scaler.transform(X_test_clean)

            # Candidate models with noise-resistant regularizations
            models = {
                "Logistic Regression": LogisticRegression(
                    C=0.1, max_iter=1000, random_state=42
                ),
                "KNN": KNeighborsClassifier(n_neighbors=25, weights="distance"),
                "SVM": SVC(C=0.5, kernel="rbf", probability=True, random_state=42),
                "Decision Tree": DecisionTreeClassifier(
                    max_depth=3, min_samples_leaf=20, random_state=42
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=150,
                    max_depth=4,
                    min_samples_leaf=15,
                    random_state=42,
                ),
                "Gradient Boosting": GradientBoostingClassifier(
                    n_estimators=90,
                    learning_rate=0.03,
                    max_depth=3,
                    min_samples_leaf=15,
                    random_state=42,
                ),
                "XGBoost": XGBClassifier(
                    n_estimators=90,
                    learning_rate=0.03,
                    max_depth=3,
                    subsample=0.8,
                    random_state=42,
                    eval_metric="logloss",
                ),
            }

            report = {}
            trained_models = {}

            tau = self.confidence_threshold

            for name, model in models.items():
                use_scaled = name in SCALE_SENSITIVE
                tr_X = X_train_scaled if use_scaled else X_train_clean
                te_X = X_test_scaled if use_scaled else X_test_clean

                model.fit(tr_X, y_train)
                trained_models[name] = model

                all_preds = model.predict(te_X)
                all_acc = accuracy_score(y_test, all_preds)

                # Probabilities & Sniper Confidence Evaluation
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(te_X)[:, 1]
                    roc_auc = roc_auc_score(y_test, probs)

                    # Sniper mask: high-conviction days only
                    sniper_mask = (probs >= tau) | (probs <= (1 - tau))
                    if sniper_mask.sum() > 0:
                        sniper_preds = (probs[sniper_mask] >= 0.5).astype(int)
                        sniper_acc = accuracy_score(y_test[sniper_mask], sniper_preds)
                        sniper_coverage = round(float(sniper_mask.sum() / len(y_test)), 4)
                    else:
                        sniper_acc = all_acc
                        sniper_coverage = 1.0
                else:
                    roc_auc = None
                    sniper_acc = all_acc
                    sniper_coverage = 1.0

                report[name] = {
                    "Accuracy": round(float(all_acc), 4),
                    "Sniper_Accuracy": round(float(sniper_acc), 4),
                    "Sniper_Coverage": round(float(sniper_coverage * 100), 1),
                    "Precision": round(float(precision_score(y_test, all_preds, zero_division=0)), 4),
                    "Recall": round(float(recall_score(y_test, all_preds, zero_division=0)), 4),
                    "F1 Score": round(float(f1_score(y_test, all_preds, zero_division=0)), 4),
                    "ROC-AUC": round(float(roc_auc), 4) if roc_auc is not None else None,
                }

            report["Baseline (Majority Class)"] = {
                "Accuracy": baseline_accuracy,
                "Sniper_Accuracy": baseline_accuracy,
                "Sniper_Coverage": 100.0,
                "Precision": None,
                "Recall": None,
                "F1 Score": None,
                "ROC-AUC": None,
            }

            real_models_report = {k: v for k, v in report.items() if k in trained_models}

            # Select model maximizing Sniper Accuracy & ROC-AUC
            best_model_name = max(
                real_models_report,
                key=lambda m: (
                    real_models_report[m]["Sniper_Accuracy"],
                    real_models_report[m]["ROC-AUC"] if real_models_report[m]["ROC-AUC"] is not None else -1,
                ),
            )
            best_model = trained_models[best_model_name]
            best_score = real_models_report[best_model_name]["Sniper_Accuracy"]

            logging.info(
                f"Best Model: {best_model_name} | Sniper Accuracy: {best_score} | Baseline: {baseline_accuracy}"
            )

            save_object(self.model_trainer_config.trained_model_file_path, best_model)
            save_object(self.model_trainer_config.scaler_file_path, scaler)

            with open(self.model_trainer_config.model_report_file_path, "w") as f:
                json.dump(report, f, indent=4)

            return best_model_name, best_score, report

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    trainer = ModelTrainer()
    best_name, best_score, rep = trainer.initiate_model_trainer(
        os.path.join(ARTIFACTS_DIR, "processed_data.csv")
    )
    print("Best Model:", best_name, "Sniper Score:", best_score)
    print(json.dumps(rep, indent=4))