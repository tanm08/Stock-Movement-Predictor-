import os
import sys
import json
from dataclasses import dataclass

import pandas as pd
import numpy as np

from ta.momentum import RSIIndicator, ROCIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator

from src.exception import CustomException
from src.logger import logging

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

SWING_HORIZON_DEFAULT = 3
NOISE_THRESHOLD_DEFAULT = 0.003  # ±0.30% minimum move for decisive directional swing


@dataclass
class DataTransformationConfig:
    processed_data_path: str = os.path.join(ARTIFACTS_DIR, "processed_data.csv")
    preprocessing_info_path: str = os.path.join(ARTIFACTS_DIR, "preprocessor_info.json")


def compute_stationary_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes purely stationary technical indicators and macro context alpha.
    Eliminates raw price levels so models generalize across market regimes.
    """
    df = df.copy()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)

    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    o = df["Open"]
    v = df["Volume"]

    # ---------------- 1. Return & Candle Geometry ----------------
    df["Daily_Return"] = c.pct_change()
    df["Log_Return"] = np.log(c / c.shift(1))
    df["Return_3d"] = c.pct_change(3)
    df["Return_5d"] = c.pct_change(5)
    df["High_Low_Ratio"] = (h - l) / c
    df["Close_Open_Ratio"] = (c - o) / o
    df["Upper_Shadow"] = (h - np.maximum(o, c)) / c
    df["Lower_Shadow"] = (np.minimum(o, c) - l) / c

    # ---------------- 2. Trend & Moving Average Distances ----------------
    ma5 = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma50 = c.rolling(50, min_periods=20).mean()

    df["Close_to_MA5"] = c / ma5 - 1
    df["Close_to_MA10"] = c / ma10 - 1
    df["Close_to_MA20"] = c / ma20 - 1
    df["Close_to_MA50"] = c / ma50 - 1
    df["MA5_to_MA20"] = ma5 / ma20 - 1
    df["MA10_to_MA50"] = ma10 / ma50 - 1

    ema10 = EMAIndicator(close=c, window=10).ema_indicator()
    ema20 = EMAIndicator(close=c, window=20).ema_indicator()
    df["EMA10_to_EMA20"] = ema10 / ema20 - 1

    # MACD Trend Difference
    macd = MACD(close=c)
    df["MACD_Diff"] = macd.macd_diff() / c

    # ---------------- 3. Momentum & Oscillators ----------------
    df["RSI"] = RSIIndicator(close=c, window=14).rsi() / 100.0
    df["ROC"] = ROCIndicator(close=c, window=10).roc() / 100.0

    # ---------------- 4. Volatility & Bands ----------------
    df["Rolling_Volatility"] = df["Daily_Return"].rolling(window=10).std()
    atr = AverageTrueRange(high=h, low=l, close=c, window=14)
    df["ATR_Pct"] = atr.average_true_range() / c

    bb = BollingerBands(close=c, window=20, window_dev=2)
    bb_high = bb.bollinger_hband()
    bb_low = bb.bollinger_lband()
    df["Bollinger_Pct_B"] = (c - bb_low) / (bb_high - bb_low + 1e-8)
    df["Bollinger_Width_Pct"] = (bb_high - bb_low) / ma20

    # ---------------- 5. Volume Momentum ----------------
    df["Volume_Change"] = v.pct_change()
    df["Volume_to_MA10"] = v / v.rolling(10).mean() - 1
    obv = OnBalanceVolumeIndicator(close=c, volume=v).on_balance_volume()
    df["OBV_Pct_Change"] = obv.pct_change()

    # ---------------- 6. Multi-Asset Macro Context Features ----------------
    if "Nifty_Close" in df.columns:
        nifty = df["Nifty_Close"]
        nifty_ret = nifty.pct_change()
        df["Nifty_Daily_Return"] = nifty_ret
        df["Nifty_5d_Return"] = nifty.pct_change(5)
        df["Nifty_to_MA20"] = nifty / nifty.rolling(20, min_periods=5).mean() - 1
        df["Stock_vs_Nifty_RS"] = df["Daily_Return"] - nifty_ret
    else:
        # Synthetic fallback if macro data not present
        df["Nifty_Daily_Return"] = df["Daily_Return"] * 0.7
        df["Nifty_5d_Return"] = df["Return_5d"] * 0.7
        df["Nifty_to_MA20"] = df["Close_to_MA20"] * 0.7
        df["Stock_vs_Nifty_RS"] = df["Daily_Return"] * 0.3

    if "Crude_Close" in df.columns:
        crude = df["Crude_Close"]
        df["Crude_5d_Return"] = crude.pct_change(5)
    else:
        df["Crude_5d_Return"] = 0.0

    if "USDINR_Close" in df.columns:
        usdinr = df["USDINR_Close"]
        df["USDINR_5d_Return"] = usdinr.pct_change(5)
    else:
        df["USDINR_5d_Return"] = 0.0

    # ---------------- 7. Lagged Returns ----------------
    df["Lag1_Return"] = df["Daily_Return"].shift(1)
    df["Lag2_Return"] = df["Daily_Return"].shift(2)
    df["Lag3_Return"] = df["Daily_Return"].shift(3)
    df["Lag5_Return"] = df["Daily_Return"].shift(5)

    return df


class DataTransformation:
    def __init__(self, swing_horizon=SWING_HORIZON_DEFAULT, noise_threshold=NOISE_THRESHOLD_DEFAULT):
        self.data_transformation_config = DataTransformationConfig()
        self.swing_horizon = swing_horizon
        self.noise_threshold = noise_threshold

    def initiate_data_transformation(self, train_path, test_path):
        logging.info("Data Transformation Started (3-Day Swing & Noise-Filtered)")

        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Train and Test dataset loaded successfully")

            df = pd.concat([train_df, test_df], ignore_index=True)

            close_prices = df["Close"].copy()
            dates = df["Date"].copy() if "Date" in df.columns else None

            # Compute stationary features
            feature_df = compute_stationary_features(df)

            # ---------------- Target: Multi-Day Swing Return with Noise Thresholding ----------------
            # Forward swing return over next `swing_horizon` (e.g. 3 days)
            forward_swing_return = (close_prices.shift(-self.swing_horizon) - close_prices) / close_prices

            # Noise Thresholding: Only classify decisive moves
            target = pd.Series(index=df.index, dtype=float)
            target[forward_swing_return > self.noise_threshold] = 1.0   # Bullish Swing
            target[forward_swing_return < -self.noise_threshold] = 0.0  # Bearish Swing
            # Moves within [-threshold, +threshold] remain NaN and are dropped from training

            feature_df["Target"] = target
            feature_df["Forward_Swing_Return"] = forward_swing_return
            feature_df["Raw_Close"] = close_prices
            if dates is not None:
                feature_df["Date"] = dates

            # Drop non-stationary raw price levels
            raw_columns_to_drop = [
                "Open", "High", "Low", "Close", "Volume",
                "Nifty_Close", "Crude_Close", "USDINR_Close"
            ]
            for col in raw_columns_to_drop:
                if col in feature_df.columns:
                    feature_df.drop(columns=[col], inplace=True)

            # Drop initial warm-up NaNs and flat noise / boundary NaNs
            feature_df.dropna(inplace=True)
            feature_df.reset_index(drop=True, inplace=True)

            os.makedirs(ARTIFACTS_DIR, exist_ok=True)
            feature_df.to_csv(self.data_transformation_config.processed_data_path, index=False)

            model_feature_columns = [
                c for c in feature_df.columns
                if c not in ["Date", "Target", "Raw_Close", "Forward_Swing_Return"]
            ]

            preprocessing_info = {
                "features": model_feature_columns,
                "target": "Target",
                "swing_horizon": self.swing_horizon,
                "noise_threshold": self.noise_threshold,
                "total_features": len(model_feature_columns),
            }

            with open(self.data_transformation_config.preprocessing_info_path, "w") as f:
                json.dump(preprocessing_info, f, indent=4)

            logging.info(
                f"Data Transformation Complete. Features: {len(model_feature_columns)}, Rows retained: {len(feature_df)}"
            )

            return self.data_transformation_config.processed_data_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion

    data_ingestion = DataIngestion()
    train_path, test_path = data_ingestion.initiate_data_ingestion()

    data_transformation = DataTransformation()
    processed_path = data_transformation.initiate_data_transformation(train_path, test_path)
    print(f"Processed File : {processed_path}")