import os
import sys
import json
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.utils import save_object, load_object, evaluate_models
from src.components.data_transformation import compute_stationary_features, DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.backtester import Backtester
from src.pipeline.predict_pipeline import PredictPipeline
from app import app


class TestStockPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts_dir = os.path.join(PROJECT_DIR, "artifacts")
        cls.client = app.test_client()

    # ---------------- 1. Utils & Serialization Tests ----------------
    def test_save_and_load_object(self):
        """Verify generic pickle saver and loader work correctly."""
        test_obj = {"key": "value", "numbers": [1, 2, 3]}
        temp_path = os.path.join(self.artifacts_dir, "temp_test_obj.pkl")
        save_object(temp_path, test_obj)
        self.assertTrue(os.path.exists(temp_path))

        loaded_obj = load_object(temp_path)
        self.assertEqual(test_obj, loaded_obj)

        if os.path.exists(temp_path):
            os.remove(temp_path)

    # ---------------- 2. Feature Engineering & Stationarity Tests ----------------
    def test_compute_stationary_features(self):
        """Verify feature engineering produces non-empty, stationary features."""
        # Create synthetic OHLCV data
        dates = pd.date_range("2024-01-01", periods=60)
        np.random.seed(42)
        base_price = 100.0 + np.cumsum(np.random.randn(60) * 1.5)
        mock_df = pd.DataFrame({
            "Date": dates,
            "Open": base_price + np.random.randn(60) * 0.2,
            "High": base_price + 1.5,
            "Low": base_price - 1.5,
            "Close": base_price,
            "Volume": np.random.randint(10000, 50000, size=60),
        })

        feat_df = compute_stationary_features(mock_df)

        # Check key stationary features exist
        expected_cols = [
            "Daily_Return", "Log_Return", "High_Low_Ratio", "Close_Open_Ratio",
            "Close_to_MA5", "Close_to_MA20", "RSI", "ROC", "Bollinger_Pct_B",
            "Lag1_Return", "Lag5_Return"
        ]
        for col in expected_cols:
            self.assertIn(col, feat_df.columns, f"Missing feature: {col}")

        # Check that RSI is normalized between 0 and 1
        clean_rsi = feat_df["RSI"].dropna()
        self.assertTrue((clean_rsi >= 0.0).all() and (clean_rsi <= 1.0).all())

    def test_preprocessor_info_stationarity(self):
        """Ensure no raw price levels are included in model features list."""
        info_path = os.path.join(self.artifacts_dir, "preprocessor_info.json")
        self.assertTrue(os.path.exists(info_path), "preprocessor_info.json must exist")

        with open(info_path, "r") as f:
            info = json.load(f)

        features = info["features"]
        # Raw prices that must NOT be present in model input
        forbidden_raw = ["Close", "Open", "High", "Low", "Volume", "Raw_Close", "MA5", "MA10", "MA20"]
        for forbidden in forbidden_raw:
            self.assertNotIn(forbidden, features, f"Raw price level '{forbidden}' leaked into features!")

    # ---------------- 3. Model Training & Artifacts Tests ----------------
    def test_model_artifacts_exist(self):
        """Check all essential model training artifacts exist and are non-empty."""
        model_path = os.path.join(self.artifacts_dir, "model.pkl")
        scaler_path = os.path.join(self.artifacts_dir, "scaler.pkl")
        report_path = os.path.join(self.artifacts_dir, "model_report.json")

        self.assertTrue(os.path.exists(model_path), "model.pkl is missing")
        self.assertTrue(os.path.exists(scaler_path), "scaler.pkl is missing")
        self.assertTrue(os.path.exists(report_path), "model_report.json is missing")

        with open(report_path, "r") as f:
            report = json.load(f)

        self.assertIn("Baseline (Majority Class)", report)
        self.assertIn("Accuracy", report["Baseline (Majority Class)"])
        self.assertGreater(len(report), 2, "Report should contain candidate models")

    # ---------------- 4. Backtest Simulation Tests ----------------
    def test_backtest_report(self):
        """Verify backtest metrics, transaction friction, and equity curve."""
        backtest_path = os.path.join(self.artifacts_dir, "backtest_report.json")
        plot_path = os.path.join(self.artifacts_dir, "backtest_equity_curve.png")

        self.assertTrue(os.path.exists(backtest_path), "backtest_report.json is missing")
        self.assertTrue(os.path.exists(plot_path), "backtest_equity_curve.png is missing")

        with open(backtest_path, "r") as f:
            b_report = json.load(f)

        self.assertIn("Strategy", b_report)
        self.assertIn("Buy_and_Hold", b_report)
        self.assertIn("Transaction_Friction_Deducted_Pct", b_report)

        strategy = b_report["Strategy"]
        self.assertIn("Total_Return_Pct", strategy)
        self.assertIn("Gross_Return_Pct", strategy)
        self.assertIn("Sharpe_Ratio", strategy)
        self.assertIn("Max_Drawdown_Pct", strategy)
        self.assertIn("Win_Rate_Pct", strategy)

        # Gross return should be higher than or equal to Net return after transaction fees
        self.assertGreaterEqual(strategy["Gross_Return_Pct"], strategy["Total_Return_Pct"])

    # ---------------- 5. Predict Pipeline Tests ----------------
    def test_predict_pipeline_inference(self):
        """Test inference on a valid feature vector."""
        pipeline = PredictPipeline()
        processed_path = os.path.join(self.artifacts_dir, "processed_data.csv")
        self.assertTrue(os.path.exists(processed_path), "processed_data.csv must exist")

        df = pd.read_csv(processed_path)
        with open(os.path.join(self.artifacts_dir, "preprocessor_info.json"), "r") as f:
            info = json.load(f)

        features = info["features"]
        sample_input = df[features].iloc[[-1]]

        pred, prob = pipeline.predict(sample_input)
        self.assertIn(int(pred[0]), [0, 1], "Prediction must be 0 or 1")
        if prob is not None:
            self.assertTrue(0.0 <= float(prob[0]) <= 1.0, "Probability must be between 0 and 1")

    def test_predict_pipeline_live(self):
        """Test predict_live method returns expected structure."""
        pipeline = PredictPipeline()
        result = pipeline.predict_live("RELIANCE.NS")

        self.assertIsInstance(result, dict)
        self.assertIn("ticker", result)
        self.assertIn("last_date", result)
        self.assertIn("last_close", result)
        self.assertIn("prediction", result)
        self.assertIn(result["prediction"], [0, 1])

    # ---------------- 6. Web Application Endpoints Tests ----------------
    def test_flask_index_page(self):
        """Test GET / returns 200 and renders HTML dashboard."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model Arena", response.data)
        self.assertIn(b"Algorithmic Swing Trader", response.data)

    def test_flask_api_status(self):
        """Test GET /api/status returns valid JSON structure."""
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn("running", data)
        self.assertIn("stage", data)
        self.assertIn("completed_stages", data)

    def test_flask_predict_get(self):
        """Test GET /predict renders the prediction form."""
        response = self.client.get("/predict")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Live Market Sniper Predictor", response.data)

    def test_flask_predict_post(self):
        """Test POST /predict with a ticker returns 200 and prediction."""
        response = self.client.post("/predict", data={"ticker": "RELIANCE.NS"})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"RELIANCE.NS", response.data)
        self.assertTrue(
            b"BUY" in response.data or b"SELL" in response.data or b"WAIT" in response.data
        )

    def test_flask_serve_artifacts(self):
        """Test artifact endpoints serve images and json correctly."""
        res_json = self.client.get("/artifacts/model_report.json")
        self.assertEqual(res_json.status_code, 200)
        res_json.close()

        res_img = self.client.get("/artifacts/backtest_equity_curve.png")
        self.assertEqual(res_img.status_code, 200)
        res_img.close()


if __name__ == "__main__":
    unittest.main()
