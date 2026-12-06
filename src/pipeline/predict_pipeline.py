import os
import sys
import json
from datetime import datetime

import pandas as pd
import numpy as np
import yfinance as yf

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object
from src.components.data_transformation import compute_stationary_features

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")


class PredictPipeline:
    """
    Inference-time pipeline for Selective Sniper Trading:
    Supports 3-day swing predictions, macro context integration,
    and confidence-based conviction ratings.
    """

    def __init__(self):
        self.model_path = os.path.join(ARTIFACTS_DIR, "model.pkl")
        self.scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
        self.preprocessor_info_path = os.path.join(ARTIFACTS_DIR, "preprocessor_info.json")

    def predict(self, features_df: pd.DataFrame):
        try:
            model = load_object(self.model_path)
            scaler = load_object(self.scaler_path)

            with open(self.preprocessor_info_path, "r") as f:
                preprocessing_info = json.load(f)

            expected_features = preprocessing_info["features"]

            missing = set(expected_features) - set(features_df.columns)
            if missing:
                raise ValueError(f"Missing required features: {missing}")

            clean_df = features_df[expected_features].replace([float("inf"), float("-inf")], 0).fillna(0)

            model_name = type(model).__name__
            scale_needed = {"LogisticRegression", "KNeighborsClassifier", "SVC"}

            if model_name in scale_needed:
                features_scaled = scaler.transform(clean_df)
                prediction = model.predict(features_scaled)
                probability = (
                    model.predict_proba(features_scaled)[:, 1]
                    if hasattr(model, "predict_proba")
                    else None
                )
            else:
                prediction = model.predict(clean_df)
                probability = (
                    model.predict_proba(clean_df)[:, 1]
                    if hasattr(model, "predict_proba")
                    else None
                )

            return prediction, probability

        except Exception as e:
            raise CustomException(e, sys)

    def predict_live(self, ticker: str = "RELIANCE.NS"):
        """
        Fetches live market data + macro context, computes stationary features,
        and generates a high-conviction sniper trading recommendation.
        """
        try:
            logging.info(f"Live Sniper inference for ticker: {ticker}")
            ticker_clean = ticker.strip().upper()

            # 1. Fetch live stock data
            try:
                df = yf.download(ticker_clean, period="4mo", auto_adjust=True, progress=False)
            except Exception as net_err:
                logging.warning(f"Live fetch failed: {net_err}")
                df = pd.DataFrame()

            # Offline fallback
            if df.empty:
                raw_path = os.path.join(ARTIFACTS_DIR, "data.csv")
                if os.path.exists(raw_path):
                    logging.warning(f"Live fetch empty. Falling back to cached data at {raw_path}")
                    df = pd.read_csv(raw_path)
                else:
                    raise ValueError(f"No market data found for ticker '{ticker_clean}'.")

            # Flatten MultiIndex columns
            if isinstance(df.columns, pd.MultiIndex):
                if "Close" in df.columns.get_level_values(0):
                    df.columns = df.columns.get_level_values(0)
                elif "Close" in df.columns.get_level_values(1):
                    df.columns = df.columns.get_level_values(1)
                else:
                    df.columns = [c[0] for c in df.columns]

            if "Date" not in df.columns:
                df.reset_index(inplace=True)

            df["Date"] = pd.to_datetime(df["Date"])
            df.sort_values("Date", inplace=True)
            df.reset_index(drop=True, inplace=True)

            last_date = df["Date"].iloc[-1].strftime("%b %d, %Y")
            last_close = round(float(df["Close"].iloc[-1]), 2)
            prev_close = round(float(df["Close"].iloc[-2]), 2) if len(df) > 1 else last_close
            daily_change_pct = round(((last_close - prev_close) / prev_close) * 100, 2)

            # 2. Macro context
            if "Nifty_Close" not in df.columns:
                try:
                    nifty_df = yf.download("^NSEI", period="4mo", auto_adjust=True, progress=False)
                    if not nifty_df.empty:
                        if isinstance(nifty_df.columns, pd.MultiIndex):
                            nifty_df.columns = nifty_df.columns.get_level_values(0)
                        nifty_df.reset_index(inplace=True)
                        nifty_df["Date"] = pd.to_datetime(nifty_df["Date"])
                        n_sub = nifty_df[["Date", "Close"]].rename(columns={"Close": "Nifty_Close"})
                        df = pd.merge(df, n_sub, on="Date", how="left")
                except Exception:
                    pass

            # Compute features
            feature_df = compute_stationary_features(df)
            feature_df.dropna(inplace=True)
            feature_df.reset_index(drop=True, inplace=True)

            if feature_df.empty:
                raise ValueError("Insufficient history for technical indicator warmup (min 30 bars needed).")

            latest_row = feature_df.iloc[[-1]]
            pred, prob = self.predict(latest_row)

            prob_val = float(prob[0]) if prob is not None else 0.50
            prob_pct = round(prob_val * 100, 1)

            # ---------------- Conviction Grading ----------------
            if prob_val >= 0.60:
                verdict = "STRONG BUY"
                badge_class = "badge-strong-buy"
                conviction = "HIGH CONVICTION"
                action_text = f"High probability bullish swing detected ({prob_pct}%). Strong upside momentum aligned across technical & macro indicators."
            elif prob_val >= 0.55:
                verdict = "BUY"
                badge_class = "badge-buy"
                conviction = "MODERATE CONVICTION"
                action_text = f"Bullish swing probability ({prob_pct}%) clears the 55% conviction threshold. Favorable risk/reward for 3-day horizon."
            elif prob_val > 0.45:
                verdict = "WAIT / NO TRADE"
                badge_class = "badge-wait"
                conviction = "NEUTRAL / MARKET NOISE"
                action_text = f"Model probability is neutral ({prob_pct}%). Market direction is uncertain. Selective Sniper rule advises waiting in cash to preserve capital."
            elif prob_val > 0.40:
                verdict = "SELL"
                badge_class = "badge-sell"
                conviction = "MODERATE BEARISH"
                action_text = f"Downside swing bias detected ({100 - prob_pct}% downward probability). Avoid fresh longs or tighten stop-losses."
            else:
                verdict = "STRONG SELL"
                badge_class = "badge-strong-sell"
                conviction = "HIGH CONVICTION BEARISH"
                action_text = f"High probability downward swing ({100 - prob_pct}%). Strong selling pressure across indicators."

            # Technical details for UI display
            rsi_val = round(float(latest_row["RSI"].iloc[0] * 100), 1) if "RSI" in latest_row.columns else 50.0
            ma20_dist = round(float(latest_row["Close_to_MA20"].iloc[0] * 100), 2) if "Close_to_MA20" in latest_row.columns else 0.0
            vol_change = round(float(latest_row["Volume_Change"].iloc[0] * 100), 1) if "Volume_Change" in latest_row.columns else 0.0
            rs_nifty = round(float(latest_row["Stock_vs_Nifty_RS"].iloc[0] * 100), 2) if "Stock_vs_Nifty_RS" in latest_row.columns else 0.0

            return {
                "ticker": ticker_clean,
                "last_date": last_date,
                "last_close": last_close,
                "daily_change_pct": daily_change_pct,
                "prediction": int(pred[0]),
                "probability": prob_val,
                "probability_pct": prob_pct,
                "verdict": verdict,
                "badge_class": badge_class,
                "conviction": conviction,
                "action_text": action_text,
                "rsi": rsi_val,
                "ma20_distance": ma20_dist,
                "volume_change": vol_change,
                "relative_strength_nifty": rs_nifty,
            }

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    p = PredictPipeline()
    res = p.predict_live("RELIANCE.NS")
    print(json.dumps(res, indent=4))