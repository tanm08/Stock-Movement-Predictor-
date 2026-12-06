import os
import sys
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")


@dataclass
class BacktestConfig:
    equity_curve_plot_path: str = os.path.join(ARTIFACTS_DIR, "backtest_equity_curve.png")
    backtest_report_path: str = os.path.join(ARTIFACTS_DIR, "backtest_report.json")


class Backtester:
    """
    Simulates a Sniper Selective Trading Strategy:
      - Takes positions strictly on High Conviction (prob >= tau or prob <= 1-tau)
      - Stays in cash during low-conviction market noise, avoiding whipsaw & fees
      - Incorporates realistic turnover transaction costs (0.10% per trade)
    """

    def __init__(self, confidence_threshold=0.55):
        self.config = BacktestConfig()
        self.confidence_threshold = confidence_threshold
        self.model_path = os.path.join(ARTIFACTS_DIR, "model.pkl")
        self.scaler_path = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
        self.preprocessor_info_path = os.path.join(ARTIFACTS_DIR, "preprocessor_info.json")

    def _max_drawdown(self, cumulative_returns: pd.Series) -> float:
        running_max = cumulative_returns.cummax()
        drawdown = (cumulative_returns - running_max) / running_max
        return round(float(drawdown.min()), 4)

    def _sharpe_ratio(self, daily_returns: pd.Series, risk_free_rate: float = 0.0) -> float:
        excess_returns = daily_returns - (risk_free_rate / 252)
        if excess_returns.std() == 0 or np.isnan(excess_returns.std()):
            return 0.0
        return round(float((excess_returns.mean() / excess_returns.std()) * np.sqrt(252)), 4)

    def run_backtest(self, processed_data_path: str):
        try:
            logging.info("Sniper Selective Backtesting Started")

            df = pd.read_csv(processed_data_path)
            if "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])

            split_idx = int(len(df) * 0.80)
            test_df = df.iloc[split_idx:].reset_index(drop=True)

            model = load_object(self.model_path)
            scaler = load_object(self.scaler_path)

            with open(self.preprocessor_info_path, "r") as f:
                preprocessing_info = json.load(f)

            feature_columns = preprocessing_info["features"]
            X_test = test_df[feature_columns].replace([float("inf"), float("-inf")], 0).fillna(0)

            model_name = type(model).__name__
            scale_needed = {"LogisticRegression", "KNeighborsClassifier", "SVC"}

            if model_name in scale_needed:
                X_test_input = scaler.transform(X_test)
            else:
                X_test_input = X_test

            # Model probabilities
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test_input)[:, 1]
            else:
                raw_preds = model.predict(X_test_input)
                probs = np.where(raw_preds == 1, 0.60, 0.40)

            # Daily forward return for simulation
            price_col = "Raw_Close" if "Raw_Close" in test_df.columns else "Close"
            test_df["Daily_Fwd_Return"] = test_df[price_col].shift(-1) / test_df[price_col] - 1

            # Align lengths
            test_df = test_df.iloc[:-1].copy()
            probs = probs[:-1]

            tau = self.confidence_threshold

            # ---------------- Sniper Rule: Selective Trading ----------------
            # Signal = 1 if prob >= tau (Bullish conviction)
            # Signal = 0 if prob < tau (CASH - either bearish conviction or neutral noise)
            signals = np.where(probs >= tau, 1, 0)
            test_df["Signal"] = signals
            test_df["Probability"] = probs

            # Count High-Conviction trading decisions
            high_conf_bullish = (probs >= tau)
            high_conf_bearish = (probs <= (1 - tau))
            neutral_noise_days = (~high_conf_bullish) & (~high_conf_bearish)

            # Realistic transaction costs: 0.10% per position change
            TRANSACTION_COST = 0.0010
            position_changes = pd.Series(signals).diff().abs().fillna(signals[0])
            trade_fees = position_changes * TRANSACTION_COST

            # Strategy returns
            test_df["Strategy_Gross_Return"] = np.where(test_df["Signal"] == 1, test_df["Daily_Fwd_Return"], 0.0)
            test_df["Strategy_Net_Return"] = test_df["Strategy_Gross_Return"] - trade_fees.values

            # Cumulative equity curves
            test_df["Strategy_Cumulative_Net"] = (1 + test_df["Strategy_Net_Return"]).cumprod()
            test_df["Strategy_Cumulative_Gross"] = (1 + test_df["Strategy_Gross_Return"]).cumprod()
            test_df["BuyHold_Cumulative"] = (1 + test_df["Daily_Fwd_Return"]).cumprod()

            strategy_net_ret = round(float(test_df["Strategy_Cumulative_Net"].iloc[-1] - 1), 4)
            strategy_gross_ret = round(float(test_df["Strategy_Cumulative_Gross"].iloc[-1] - 1), 4)
            buyhold_ret = round(float(test_df["BuyHold_Cumulative"].iloc[-1] - 1), 4)

            strategy_sharpe = self._sharpe_ratio(test_df["Strategy_Net_Return"])
            buyhold_sharpe = self._sharpe_ratio(test_df["Daily_Fwd_Return"])

            strategy_max_dd = self._max_drawdown(test_df["Strategy_Cumulative_Net"])
            buyhold_max_dd = self._max_drawdown(test_df["BuyHold_Cumulative"])

            active_trades = test_df[test_df["Signal"] == 1]
            win_rate = (
                round(float((active_trades["Daily_Fwd_Return"] > 0).mean()), 4)
                if len(active_trades) > 0
                else None
            )

            # High-Confidence Accuracy on directional swing target
            if "Target" in test_df.columns:
                decisive_mask = high_conf_bullish | high_conf_bearish
                if decisive_mask.sum() > 0:
                    decisive_preds = np.where(probs[decisive_mask] >= 0.5, 1, 0)
                    sniper_accuracy = round(float((decisive_preds == test_df["Target"][decisive_mask]).mean() * 100), 2)
                else:
                    sniper_accuracy = None
            else:
                sniper_accuracy = None

            report = {
                "Strategy": {
                    "Total_Return_Pct": round(strategy_net_ret * 100, 2),
                    "Gross_Return_Pct": round(strategy_gross_ret * 100, 2),
                    "Sharpe_Ratio": strategy_sharpe,
                    "Max_Drawdown_Pct": round(strategy_max_dd * 100, 2),
                    "Win_Rate_Pct": round(win_rate * 100, 2) if win_rate is not None else None,
                    "Number_of_Trades": int(position_changes.sum()),
                    "Active_Market_Days": int(high_conf_bullish.sum()),
                    "Cash_Preserved_Days": int(neutral_noise_days.sum()),
                    "Sniper_Accuracy_Pct": sniper_accuracy,
                },
                "Buy_and_Hold": {
                    "Total_Return_Pct": round(buyhold_ret * 100, 2),
                    "Sharpe_Ratio": buyhold_sharpe,
                    "Max_Drawdown_Pct": round(buyhold_max_dd * 100, 2),
                },
                "Beats_Buy_and_Hold": bool(strategy_net_ret > buyhold_ret),
                "Transaction_Friction_Deducted_Pct": round(float(trade_fees.sum() * 100), 2),
            }

            os.makedirs(ARTIFACTS_DIR, exist_ok=True)
            with open(self.config.backtest_report_path, "w") as f:
                json.dump(report, f, indent=4)

            # ---------------- Sleek Dark-Themed Plot matching new UI ----------------
            plt.style.use("dark_background")
            fig, ax = plt.subplots(figsize=(10, 4.8), facecolor="#0B0F19")
            ax.set_facecolor("#111827")

            date_col = test_df["Date"] if "Date" in test_df.columns else range(len(test_df))
            ax.plot(
                date_col, test_df["Strategy_Cumulative_Net"],
                label="Sniper Strategy (Net of Fees)",
                color="#10B981", linewidth=2.2
            )
            ax.plot(
                date_col, test_df["BuyHold_Cumulative"],
                label="Buy & Hold Benchmark",
                color="#6B7280", linestyle="--", linewidth=1.5
            )

            ax.set_title("Capital Growth: Selective Sniper Strategy vs Passive Buy & Hold", color="#F3F4F6", fontsize=12, pad=12, fontweight="600")
            ax.set_xlabel("Date", color="#9CA3AF", fontsize=10)
            ax.set_ylabel("Growth of Capital (Base ₹1.0)", color="#9CA3AF", fontsize=10)
            ax.grid(True, linestyle=":", alpha=0.25, color="#374151")
            ax.tick_params(colors="#9CA3AF", labelsize=9)
            for spine in ax.spines.values():
                spine.set_color("#1F2937")

            ax.legend(facecolor="#1F2937", edgecolor="#374151", labelcolor="#F3F4F6", fontsize=9.5)
            plt.tight_layout()
            plt.savefig(self.config.equity_curve_plot_path, dpi=130, facecolor=fig.get_facecolor(), edgecolor="none")
            plt.close()

            logging.info(f"Sniper Backtest Completed: {report}")
            return report

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    backtester = Backtester()
    rep = backtester.run_backtest(os.path.join(ARTIFACTS_DIR, "processed_data.csv"))
    print(json.dumps(rep, indent=4))