import os
import sys
import json
import threading
from datetime import datetime

from flask import Flask, render_template, jsonify, redirect, url_for, send_from_directory, request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.backtester import Backtester
from src.pipeline.predict_pipeline import PredictPipeline
from src.utils import sanitize_ticker

import pandas as pd

app = Flask(__name__)

ARTIFACTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
WATCHLIST_PATH = os.path.join(ARTIFACTS_ROOT, "watchlist.json")

STAGES = ["ingestion", "transformation", "training", "backtesting"]

# ------------------------------------------------------------------
# STATUS_STORE tracks pipeline progress per ticker so multiple
# stocks can be trained independently and the UI can show each
# one's own stepper. Keyed by the SANITIZED ticker (folder-safe name).
# ------------------------------------------------------------------
STATUS_STORE = {}
STATUS_LOCK = threading.Lock()


def default_status():
    return {
        "running": False,
        "stage": None,
        "completed_stages": [],
        "message": "Idle.",
        "error": None,
        "started_at": None,
        "finished_at": None,
    }


def get_status(safe_ticker):
    with STATUS_LOCK:
        return dict(STATUS_STORE.get(safe_ticker, default_status()))


def set_status(safe_ticker, **kwargs):
    with STATUS_LOCK:
        current = STATUS_STORE.get(safe_ticker, default_status())
        current.update(kwargs)
        STATUS_STORE[safe_ticker] = current


# ------------------------------------------------------------------
# Watchlist = list of tickers (original, human-typed form) the user
# has added. Persisted to disk so it survives app restarts.
# ------------------------------------------------------------------
def load_watchlist():
    if not os.path.exists(WATCHLIST_PATH):
        return []
    with open(WATCHLIST_PATH, "r") as f:
        return json.load(f)


def save_watchlist(watchlist):
    os.makedirs(ARTIFACTS_ROOT, exist_ok=True)
    with open(WATCHLIST_PATH, "w") as f:
        json.dump(watchlist, f, indent=2)


def add_to_watchlist(ticker):
    watchlist = load_watchlist()
    if ticker not in watchlist:
        watchlist.append(ticker)
        save_watchlist(watchlist)


def load_json_artifact(safe_ticker, filename):
    path = os.path.join(ARTIFACTS_ROOT, safe_ticker, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def get_best_model(model_report):
    if not model_report:
        return None, None
    real_models = {k: v for k, v in model_report.items() if k != "Baseline (Majority Class)"}
    if not real_models:
        return None, None
    best_name = max(
        real_models,
        key=lambda m: real_models[m]["ROC-AUC"] if real_models[m]["ROC-AUC"] is not None else -1,
    )
    return best_name, real_models[best_name]["ROC-AUC"]


def run_pipeline_task(ticker, start_date, end_date):
    safe_ticker = sanitize_ticker(ticker)
    try:
        set_status(
            safe_ticker,
            running=True,
            stage="ingestion",
            completed_stages=[],
            message=f"Downloading {ticker} price history...",
            error=None,
            started_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            finished_at=None,
        )
        ingestion = DataIngestion(ticker=ticker)
        train_path, test_path = ingestion.initiate_data_ingestion(
            ticker=ticker, start_date=start_date, end_date=end_date
        )

        set_status(safe_ticker, stage="transformation", completed_stages=["ingestion"],
                    message="Engineering features (RSI, trend, volatility, lags)...")
        transformation = DataTransformation(ticker=ticker)
        processed_path = transformation.initiate_data_transformation(train_path, test_path)

        set_status(safe_ticker, stage="training", completed_stages=["ingestion", "transformation"],
                    message="Training 7 candidate models + baseline...")
        trainer = ModelTrainer(ticker=ticker)
        best_name, best_score, report = trainer.initiate_model_trainer(processed_path)

        set_status(safe_ticker, stage="backtesting",
                    completed_stages=["ingestion", "transformation", "training"],
                    message="Simulating strategy vs buy-and-hold...")
        backtester = Backtester(ticker=ticker)
        backtest_report = backtester.run_backtest(processed_path)

        set_status(
            safe_ticker,
            running=False,
            stage="done",
            completed_stages=STAGES,
            message=f"Done. Best model: {best_name} (ROC-AUC {best_score}).",
            finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    except Exception as e:
        set_status(
            safe_ticker,
            running=False,
            stage="error",
            message="Pipeline failed.",
            error=str(e),
            finished_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )


@app.route("/")
def index():
    watchlist = load_watchlist()
    cards = []
    for ticker in watchlist:
        safe_ticker = sanitize_ticker(ticker)
        model_report = load_json_artifact(safe_ticker, "model_report.json")
        backtest_report = load_json_artifact(safe_ticker, "backtest_report.json")
        best_name, best_score = get_best_model(model_report)
        status = get_status(safe_ticker)

        cards.append({
            "ticker": ticker,
            "safe_ticker": safe_ticker,
            "status": status,
            "best_model_name": best_name,
            "best_score": best_score,
            "backtest_report": backtest_report,
            "has_results": model_report is not None,
        })

    any_running = any(c["status"]["running"] for c in cards)

    return render_template("dashboard.html", cards=cards, any_running=any_running)


@app.route("/run-pipeline", methods=["POST"])
def run_pipeline():
    ticker = request.form.get("ticker", "").strip().upper()
    start_date = request.form.get("start_date", "2015-01-01")
    end_date = request.form.get("end_date", "2025-01-01")

    if not ticker:
        return redirect(url_for("index"))

    safe_ticker = sanitize_ticker(ticker)
    status = get_status(safe_ticker)

    if not status["running"]:
        add_to_watchlist(ticker)
        thread = threading.Thread(
            target=run_pipeline_task, args=(ticker, start_date, end_date), daemon=True
        )
        thread.start()

    return redirect(url_for("stock_detail", ticker=ticker))


@app.route("/stock/<ticker>")
def stock_detail(ticker):
    safe_ticker = sanitize_ticker(ticker)
    model_report = load_json_artifact(safe_ticker, "model_report.json")
    backtest_report = load_json_artifact(safe_ticker, "backtest_report.json")
    has_equity_curve = os.path.exists(
        os.path.join(ARTIFACTS_ROOT, safe_ticker, "backtest_equity_curve.png")
    )
    best_model_name, best_score = get_best_model(model_report)
    status = get_status(safe_ticker)

    return render_template(
        "stock_detail.html",
        ticker=ticker,
        safe_ticker=safe_ticker,
        stages=STAGES,
        status=status,
        model_report=model_report,
        backtest_report=backtest_report,
        has_equity_curve=has_equity_curve,
        best_model_name=best_model_name,
        best_score=best_score,
    )


@app.route("/api/status/<ticker>")
def api_status(ticker):
    safe_ticker = sanitize_ticker(ticker)
    return jsonify(get_status(safe_ticker))


@app.route("/artifacts/<ticker>/<path:filename>")
def serve_artifact(ticker, filename):
    safe_ticker = sanitize_ticker(ticker)
    directory = os.path.join(ARTIFACTS_ROOT, safe_ticker)
    return send_from_directory(directory, filename)


@app.route("/predict/<ticker>")
def predict(ticker):
    safe_ticker = sanitize_ticker(ticker)
    processed_path = os.path.join(ARTIFACTS_ROOT, safe_ticker, "processed_data.csv")
    error = None
    prediction = None
    probability = None
    last_date = None

    if not os.path.exists(processed_path):
        error = f"No trained model yet for {ticker}. Run the pipeline first."
    else:
        try:
            df = pd.read_csv(processed_path)
            last_date = df["Date"].iloc[-1] if "Date" in df.columns else None

            feature_df = df.copy()
            if "Date" in feature_df.columns:
                feature_df = feature_df.drop(columns=["Date"])
            feature_df = feature_df.drop(columns=["Target"])
            last_row = feature_df.iloc[[-1]]

            pipeline = PredictPipeline(ticker=ticker)
            pred, prob = pipeline.predict(last_row)
            prediction = int(pred[0])
            probability = round(float(prob[0]), 4) if prob is not None else None

        except Exception as e:
            error = str(e)

    return render_template(
        "predict.html",
        ticker=ticker,
        error=error,
        prediction=prediction,
        probability=probability,
        last_date=last_date,
    )


@app.route("/remove/<ticker>", methods=["POST"])
def remove_ticker(ticker):
    watchlist = [t for t in load_watchlist() if t != ticker]
    save_watchlist(watchlist)
    return redirect(url_for("index"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=port)