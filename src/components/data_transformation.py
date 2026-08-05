import os
import sys
import json
from dataclasses import dataclass, field

import pandas as pd
import numpy as np

from ta.momentum import RSIIndicator, ROCIndicator
from ta.trend import EMAIndicator
from ta.volatility import BollingerBands, AverageTrueRange

from src.exception import CustomException
from src.logger import logging
from src.utils import get_ticker_artifacts_dir


@dataclass
class DataTransformationConfig:
    ticker: str
    processed_data_path: str = field(init=False)
    preprocessing_info_path: str = field(init=False)

    def __post_init__(self):
        base_dir = get_ticker_artifacts_dir(self.ticker)
        self.processed_data_path = os.path.join(base_dir, "processed_data.csv")
        self.preprocessing_info_path = os.path.join(base_dir, "preprocessor_info.json")


class DataTransformation:
    def __init__(self, ticker="RELIANCE.NS"):
        self.ticker = ticker
        self.data_transformation_config = DataTransformationConfig(ticker=ticker)

    def initiate_data_transformation(self, train_path, test_path):
        logging.info("Data Transformation Started")

        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logging.info("Train and Test dataset loaded successfully")

            # Merge back together — rolling window features (MA20 etc.)
            # need continuous history to "warm up". We re-split
            # chronologically again in model_trainer.py, so no
            # leakage happens (order is preserved throughout).
            df = pd.concat([train_df, test_df], ignore_index=True)

            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df.sort_values("Date", inplace=True)
                df.reset_index(drop=True, inplace=True)

            # ---------------- Price features ----------------
            df["Daily_Return"] = df["Close"].pct_change()
            df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
            df["Price_Range"] = df["High"] - df["Low"]
            df["High_Close_Diff"] = df["High"] - df["Close"]
            df["Open_Close_Diff"] = df["Open"] - df["Close"]
            df["Low_Close_Diff"] = df["Low"] - df["Close"]

            # ---------------- Trend features ----------------
            df["MA5"] = df["Close"].rolling(5).mean()
            df["MA10"] = df["Close"].rolling(10).mean()
            df["MA20"] = df["Close"].rolling(20).mean()
            df["EMA10"] = EMAIndicator(close=df["Close"], window=10).ema_indicator()
            df["EMA20"] = EMAIndicator(close=df["Close"], window=20).ema_indicator()

            # ---------------- Momentum features ----------------
            df["RSI"] = RSIIndicator(close=df["Close"], window=14).rsi()
            df["ROC"] = ROCIndicator(close=df["Close"], window=10).roc()
            df["Momentum"] = df["Close"] - df["Close"].shift(10)

            # ---------------- Volatility features ----------------
            df["Rolling_STD"] = df["Close"].rolling(window=10).std()

            atr = AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=14)
            df["ATR"] = atr.average_true_range()

            bb = BollingerBands(close=df["Close"], window=20, window_dev=2)
            df["Bollinger_Upper"] = bb.bollinger_hband()
            df["Bollinger_Lower"] = bb.bollinger_lband()
            df["Bollinger_Width"] = bb.bollinger_hband() - bb.bollinger_lband()

            # ---------------- Volume features ----------------
            df["Volume_Change"] = df["Volume"].pct_change()
            df["Volume_MA10"] = df["Volume"].rolling(10).mean()

            obv = [0]
            for i in range(1, len(df)):
                if df.loc[i, "Close"] > df.loc[i - 1, "Close"]:
                    obv.append(obv[-1] + df.loc[i, "Volume"])
                elif df.loc[i, "Close"] < df.loc[i - 1, "Close"]:
                    obv.append(obv[-1] - df.loc[i, "Volume"])
                else:
                    obv.append(obv[-1])
            df["OBV"] = obv

            # ---------------- Lag features ----------------
            df["Lag1"] = df["Close"].shift(1)
            df["Lag2"] = df["Close"].shift(2)
            df["Lag3"] = df["Close"].shift(3)
            df["Lag5"] = df["Close"].shift(5)

            # ---------------- Target ----------------
            # Predict DIRECTION, not exact price — this is what
            # the idea brief explicitly recommends. Using shift(-1)
            # here is safe: it only builds the label, features stay
            # strictly backward-looking (see rolling/shift above).
            df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

            df.dropna(inplace=True)
            df.reset_index(drop=True, inplace=True)

            os.makedirs(
                os.path.dirname(self.data_transformation_config.processed_data_path),
                exist_ok=True,
            )
            df.to_csv(self.data_transformation_config.processed_data_path, index=False)

            feature_columns = [c for c in df.columns if c not in ["Date", "Target"]]
            preprocessing_info = {
                "features": feature_columns,
                "target": "Target",
                "total_features": len(feature_columns),
            }

            with open(self.data_transformation_config.preprocessing_info_path, "w") as f:
                json.dump(preprocessing_info, f, indent=4)

            logging.info("Data Transformation Completed Successfully")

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
