import os
import sys
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object, get_ticker_artifacts_dir


@dataclass
class BacktestConfig:
    ticker: str
    equity_curve_plot_path: str = field(init=False)
    backtest_report_path: str = field(init=False)

    def __post_init__(self):
        base_dir = get_ticker_artifacts_dir(self.ticker)
        self.equity_curve_plot_path = os.path.join(base_dir, "backtest_equity_curve.png")
        self.backtest_report_path = os.path.join(base_dir, "backtest_report.json")


class Backtester:
    """
    Answers the real question: "if I had traded on this model's
    signals, would I have made money?" — separate from, and more
    important than, accuracy/ROC-AUC alone.

    Strategy simulated here is LONG-ONLY:
      - model predicts 1 (price up)   -> hold the stock for that day
      - model predicts 0 (price down) -> stay in cash (no position)
    This avoids assuming short-selling is available, which keeps
    the simulation realistic for a retail-style backtest.
    """

    def __init__(self, ticker="RELIANCE.NS"):
        self.ticker = ticker
        self.config = BacktestConfig(ticker=ticker)
        base_dir = get_ticker_artifacts_dir(ticker)
        self.model_path = os.path.join(base_dir, "model.pkl")
        self.scaler_path = os.path.join(base_dir, "scaler.pkl")
        self.preprocessor_info_path = os.path.join(base_dir, "preprocessor_info.json")

    def _max_drawdown(self, cumulative_returns: pd.Series) -> float:
        running_max = cumulative_returns.cummax()
        drawdown = (cumulative_returns - running_max) / running_max
        return round(drawdown.min(), 4)

    def _sharpe_ratio(self, daily_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
        excess_returns = daily_returns - (risk_free_rate / 252)
        if excess_returns.std() == 0:
            return 0.0
        return round((excess_returns.mean() / excess_returns.std()) * np.sqrt(252), 4)

    def run_backtest(self, processed_data_path: str):
        try:
            logging.info("Backtesting Started")

            df = pd.read_csv(processed_data_path)

            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])

            # Recreate the EXACT same chronological split used in
            # model_trainer.py (test_size=0.20, shuffle=False means
            # "last 20% of rows in order" -- no randomness involved).
            split_idx = int(len(df) * 0.80)
            test_df = df.iloc[split_idx:].reset_index(drop=True)

            model = load_object(self.model_path)
            scaler = load_object(self.scaler_path)

            with open(self.preprocessor_info_path, "r") as f:
                preprocessing_info = json.load(f)

            feature_columns = preprocessing_info["features"]
            X_test = test_df[feature_columns]

            model_name = type(model).__name__
            scale_needed_models = {"LogisticRegression", "KNeighborsClassifier", "SVC"}

            if model_name in scale_needed_models:
                X_test_input = scaler.transform(X_test)
            else:
                X_test_input = X_test

            predictions = model.predict(X_test_input)

            # Forward return = return an investor actually earns by
            # holding from day t to day t+1 -- this is what a trade
            # decided on day t's signal would realize.
            test_df["Forward_Return"] = test_df["Close"].shift(-1) / test_df["Close"] - 1
            test_df = test_df.iloc[:-1]  # last row has no forward return
            predictions = predictions[:-1]

            test_df["Signal"] = predictions
            test_df["Strategy_Return"] = np.where(
                test_df["Signal"] == 1, test_df["Forward_Return"], 0.0
            )

            # ---------------- Cumulative performance ----------------
            test_df["Strategy_Cumulative"] = (1 + test_df["Strategy_Return"]).cumprod()
            test_df["BuyHold_Cumulative"] = (1 + test_df["Forward_Return"]).cumprod()

            strategy_total_return = round(test_df["Strategy_Cumulative"].iloc[-1] - 1, 4)
            buyhold_total_return = round(test_df["BuyHold_Cumulative"].iloc[-1] - 1, 4)

            strategy_sharpe = self._sharpe_ratio(test_df["Strategy_Return"])
            buyhold_sharpe = self._sharpe_ratio(test_df["Forward_Return"])

            strategy_max_dd = self._max_drawdown(test_df["Strategy_Cumulative"])
            buyhold_max_dd = self._max_drawdown(test_df["BuyHold_Cumulative"])

            active_trades = test_df[test_df["Signal"] == 1]
            win_rate = (
                round((active_trades["Forward_Return"] > 0).mean(), 4)
                if len(active_trades) > 0
                else None
            )

            report = {
                "Strategy": {
                    "Total_Return_Pct": strategy_total_return * 100,
                    "Sharpe_Ratio": strategy_sharpe,
                    "Max_Drawdown_Pct": strategy_max_dd * 100,
                    "Win_Rate_Pct": win_rate * 100 if win_rate is not None else None,
                    "Number_of_Trades": int(len(active_trades)),
                },
                "Buy_and_Hold": {
                    "Total_Return_Pct": buyhold_total_return * 100,
                    "Sharpe_Ratio": buyhold_sharpe,
                    "Max_Drawdown_Pct": buyhold_max_dd * 100,
                },
                "Beats_Buy_and_Hold": bool(strategy_total_return > buyhold_total_return),
            }

            os.makedirs(os.path.dirname(self.config.backtest_report_path), exist_ok=True)
            with open(self.config.backtest_report_path, "w") as f:
                json.dump(report, f, indent=4)

            # ---------------- Equity curve plot ----------------
            plt.figure(figsize=(10, 5))
            plt.plot(test_df["Date"], test_df["Strategy_Cumulative"], label="Model Strategy")
            plt.plot(test_df["Date"], test_df["BuyHold_Cumulative"], label="Buy & Hold")
            plt.title("Backtest: Strategy vs Buy & Hold (Test Period)")
            plt.xlabel("Date")
            plt.ylabel("Growth of ₹1")
            plt.legend()
            plt.tight_layout()
            plt.savefig(self.config.equity_curve_plot_path)
            plt.close()

            logging.info(f"Backtest Report: {report}")
            logging.info("Backtesting Completed")

            return report

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    backtester = Backtester()
    report = backtester.run_backtest(os.path.join("artifacts", "processed_data.csv"))
    print(json.dumps(report, indent=4))
