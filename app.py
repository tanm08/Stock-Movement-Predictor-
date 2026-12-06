import os
import sys
import json
import threading
from datetime import datetime

from flask import Flask, render_template, jsonify, redirect, url_for, send_from_directory, request

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.backtester import Backtester
from src.pipeline.predict_pipeline import PredictPipeline

app = Flask(__name__)

ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

# ------------------------------------------------------------------
# Pipeline Status
# ------------------------------------------------------------------
STAGES = ["ingestion", "transformation", "training", "backtesting"]

STATUS = {
    "running": False,
    "stage": None,
    "completed_stages": [],
    "message": "Idle. Ready to run quantitative pipeline.",
    "error": None,
    "started_at": None,
    "finished_at": None,
}
STATUS_LOCK = threading.Lock()


def set_status(**kwargs):
    with STATUS_LOCK:
        STATUS.update(kwargs)


def run_pipeline_task(ticker, start_date, end_date, swing_horizon=3, confidence_threshold=0.55):
    try:
        set_status(
            running=True,
            stage="ingestion",
            completed_stages=[],
            message=f"Fetching {ticker} + Macro context (^NSEI, Crude, USD/INR)...",
            error=None,
            started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            finished_at=None,
        )
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion(
            ticker=ticker, start_date=start_date, end_date=end_date
        )

        set_status(
            stage="transformation",
            completed_stages=["ingestion"],
            message=f"Engineering {swing_horizon}-day swing features & noise filtering...",
        )
        transformation = DataTransformation(swing_horizon=swing_horizon)
        processed_path = transformation.initiate_data_transformation(train_path, test_path)

        set_status(
            stage="training",
            completed_stages=["ingestion", "transformation"],
            message="Evaluating 7 candidate algorithms with Sniper thresholding...",
        )
        trainer = ModelTrainer(confidence_threshold=confidence_threshold)
        best_name, best_score, report = trainer.initiate_model_trainer(processed_path)

        set_status(
            stage="backtesting",
            completed_stages=["ingestion", "transformation", "training"],
            message="Running selective sniper backtest with friction deductions...",
        )
        backtester = Backtester(confidence_threshold=confidence_threshold)
        backtest_report = backtester.run_backtest(processed_path)

        set_status(
            running=False,
            stage="done",
            completed_stages=STAGES,
            message=f"Execution Complete. Best: {best_name} (Sniper Accuracy: {round(best_score * 100, 1)}%).",
            finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    except Exception as e:
        set_status(
            running=False,
            stage="error",
            message="Pipeline run failed.",
            error=str(e),
            finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )


def load_json_artifact(filename):
    path = os.path.join(ARTIFACTS_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


@app.route("/")
def index():
    model_report = load_json_artifact("model_report.json")
    backtest_report = load_json_artifact("backtest_report.json")
    has_equity_curve = os.path.exists(os.path.join(ARTIFACTS_DIR, "backtest_equity_curve.png"))

    best_model_name, best_score = None, None
    if model_report:
        real_models = {k: v for k, v in model_report.items() if k != "Baseline (Majority Class)"}
        if real_models:
            best_model_name = max(
                real_models,
                key=lambda m: (
                    real_models[m]["Sniper_Accuracy"] if "Sniper_Accuracy" in real_models[m] else real_models[m]["Accuracy"],
                    real_models[m]["ROC-AUC"] if real_models[m]["ROC-AUC"] is not None else -1,
                ),
            )
            best_score = real_models[best_model_name].get("Sniper_Accuracy", real_models[best_model_name].get("Accuracy"))

    with STATUS_LOCK:
        status_copy = dict(STATUS)

    current_date = datetime.now().strftime("%Y-%m-%d")

    return render_template(
        "index.html",
        stages=STAGES,
        status=status_copy,
        model_report=model_report,
        backtest_report=backtest_report,
        has_equity_curve=has_equity_curve,
        best_model_name=best_model_name,
        best_score=best_score,
        current_date=current_date,
    )


@app.route("/run-pipeline", methods=["POST"])
def run_pipeline():
    with STATUS_LOCK:
        already_running = STATUS["running"]
        if not already_running:
            STATUS["running"] = True
            STATUS["stage"] = "ingestion"
            STATUS["completed_stages"] = []
            STATUS["message"] = "Initializing quantitative pipeline..."
            STATUS["error"] = None
            STATUS["started_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if not already_running:
        ticker = request.form.get("ticker", "RELIANCE.NS").strip()
        start_date = request.form.get("start_date", "2015-01-01").strip()
        end_date = request.form.get("end_date")
        if not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
        else:
            end_date = end_date.strip()

        try:
            horizon = int(request.form.get("horizon", 3))
        except ValueError:
            horizon = 3

        try:
            conviction = float(request.form.get("conviction", 0.55))
        except ValueError:
            conviction = 0.55

        thread = threading.Thread(
            target=run_pipeline_task,
            args=(ticker, start_date, end_date, horizon, conviction),
            daemon=True,
        )
        thread.start()

    return redirect(url_for("index"))


@app.route("/api/status")
def api_status():
    with STATUS_LOCK:
        return jsonify(STATUS)


@app.route("/artifacts/<path:filename>")
def serve_artifact(filename):
    return send_from_directory(ARTIFACTS_DIR, filename)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    model_path = os.path.join(ARTIFACTS_DIR, "model.pkl")
    error = None
    result = None
    ticker = "RELIANCE.NS"

    if request.method == "POST":
        ticker = request.form.get("ticker", "RELIANCE.NS").strip()
    elif request.args.get("ticker"):
        ticker = request.args.get("ticker").strip()

    if not os.path.exists(model_path):
        error = "No trained model found yet. Run the training pipeline first on the dashboard."
    else:
        try:
            pipeline = PredictPipeline()
            result = pipeline.predict_live(ticker)
            ticker = result["ticker"]
        except Exception as e:
            error = f"Prediction failed for '{ticker}': {str(e)}"

    return render_template(
        "predict.html",
        error=error,
        result=result,
        ticker=ticker,
    )


if __name__ == "__main__":
    print("Server starting...")
    print("Open: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)
