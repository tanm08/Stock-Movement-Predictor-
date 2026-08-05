import os
import sys
from dataclasses import dataclass, field

import pandas as pd
import yfinance as yf
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging
from src.utils import get_ticker_artifacts_dir


@dataclass
class DataIngestionConfig:
    """
    Every tracked stock gets its own artifacts sub-folder, e.g.
    artifacts/RELIANCE_NS/..., artifacts/TCS_NS/...
    This keeps multiple stocks' data, models and reports fully
    isolated so training one never overwrites another.
    """
    ticker: str
    raw_data_path: str = field(init=False)
    train_data_path: str = field(init=False)
    test_data_path: str = field(init=False)

    def __post_init__(self):
        base_dir = get_ticker_artifacts_dir(self.ticker)
        self.raw_data_path = os.path.join(base_dir, "data.csv")
        self.train_data_path = os.path.join(base_dir, "train.csv")
        self.test_data_path = os.path.join(base_dir, "test.csv")


class DataIngestion:
    def __init__(self, ticker="RELIANCE.NS"):
        self.ticker = ticker
        self.ingestion_config = DataIngestionConfig(ticker=ticker)

    def initiate_data_ingestion(
        self,
        ticker=None,
        start_date="2015-01-01",
        end_date="2025-01-01",
    ):
        ticker = ticker or self.ticker
        logging.info("=" * 70)
        logging.info("Data Ingestion Started")

        try:
            base_dir = os.path.dirname(self.ingestion_config.raw_data_path)
            os.makedirs(base_dir, exist_ok=True)

            # Save original ticker string (pre-sanitization) so the
            # UI can always display it exactly as the user typed it.
            import json
            with open(os.path.join(base_dir, "meta.json"), "w") as f:
                json.dump({"ticker": ticker}, f)

            logging.info(f"Downloading stock data for {ticker}")

            df = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                auto_adjust=True,
                progress=False,
            )

            if df.empty:
                raise ValueError(
                    f"No data found for ticker '{ticker}'. "
                    "Check the ticker symbol or date range."
                )

            logging.info(f"Downloaded {len(df)} rows successfully.")

            # yfinance sometimes returns MultiIndex columns
            # (Ticker level + OHLCV level) — flatten to single level
            if isinstance(df.columns, pd.MultiIndex):
                logging.info("MultiIndex columns detected. Flattening columns.")
                df.columns = df.columns.get_level_values(0)

            df.reset_index(inplace=True)

            df.to_csv(self.ingestion_config.raw_data_path, index=False)
            logging.info(f"Raw dataset saved at {self.ingestion_config.raw_data_path}")

            # shuffle=False is CRITICAL for time series — never
            # randomly shuffle chronological data, it leaks future
            # information into the training set.
            train_set, test_set = train_test_split(
                df, test_size=0.20, shuffle=False
            )

            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)

            logging.info(f"Train shape: {train_set.shape} | Test shape: {test_set.shape}")
            logging.info("Data Ingestion Completed Successfully")
            logging.info("=" * 70)

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )

        except Exception as e:
            logging.error("Error occurred during Data Ingestion")
            raise CustomException(e, sys)


if __name__ == "__main__":
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()
    print("Train File :", train_path)
    print("Test File  :", test_path)
