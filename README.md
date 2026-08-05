# 📈 Stock Movement Predictor

An end-to-end, modular machine learning pipeline that predicts **next-day stock price direction** (up/down) for any yfinance-supported ticker — with a Flask dashboard to train, compare, backtest, and track multiple stocks in one place.

> ⚠️ **Educational project — not financial advice.** Predictions are model outputs from a research pipeline, not investment recommendations. See [Honest Results](#-honest-results--limitations) below.

---

## 🖥️ What it does

1. Downloads historical OHLCV price data for a stock (via `yfinance`)
2. Engineers 30+ technical features (RSI, MACD-style trend, Bollinger Bands, ATR, OBV, lag returns, etc.)
3. Trains and compares **7 classification models** + a majority-class baseline
4. Selects the best model by ROC-AUC
5. **Backtests** that model's signals against a buy-and-hold baseline (returns, Sharpe ratio, max drawdown)
6. Displays everything on a live-updating Flask dashboard — and lets you track **multiple stocks** side by side

---

## 🏗️ Architecture

```
stock_predictor/
├── app.py                          # Flask dashboard (multi-stock watchlist)
├── requirements.txt
├── setup.py
├── src/
│   ├── logger.py                   # Timestamped logging
│   ├── exception.py                # Custom exceptions with file+line tracing
│   ├── utils.py                    # save/load objects, model evaluation, ticker helpers
│   ├── components/
│   │   ├── data_ingestion.py       # yfinance download → train/test split
│   │   ├── data_transformation.py  # Feature engineering + target labeling
│   │   ├── model_trainer.py        # 7 models + baseline, best-model selection
│   │   └── backtester.py           # Strategy vs buy-and-hold simulation
│   └── pipeline/
│       ├── train_pipeline.py       # Orchestrates all 4 stages in order
│       └── predict_pipeline.py     # Loads saved artifacts, predicts on new data
├── templates/                      # Dashboard HTML (Jinja2)
├── static/style.css                # Dashboard styling
└── artifacts/<TICKER>/             # Per-stock outputs (auto-generated, gitignored)
    ├── data.csv, train.csv, test.csv
    ├── processed_data.csv
    ├── model.pkl, scaler.pkl
    ├── model_report.json
    ├── backtest_report.json
    └── backtest_equity_curve.png
```

Each tracked stock gets its **own isolated artifacts folder** (e.g. `artifacts/RELIANCE_NS/`), so training one stock never overwrites another.

---

## ⚙️ Pipeline stages

| Stage | File | What happens |
|---|---|---|
| **1. Ingestion** | `data_ingestion.py` | Downloads OHLCV data, chronological 80/20 train/test split (`shuffle=False` — never shuffle time series) |
| **2. Transformation** | `data_transformation.py` | Builds 30+ features (returns, moving averages, RSI, ROC, Bollinger Bands, ATR, OBV, lags), creates the `Target` label (`Close[t+1] > Close[t]`) |
| **3. Training** | `model_trainer.py` | Trains Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, XGBoost + a `DummyClassifier` baseline; picks the best model by ROC-AUC |
| **4. Backtesting** | `backtester.py` | Simulates a long-only strategy on the held-out test period vs buy-and-hold; reports return, Sharpe ratio, max drawdown, win rate |

---

## 🚀 Setup & Installation

### Using `venv`
```bash
cd stock_predictor
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Using `conda`
```bash
cd stock_predictor
conda create -n stockpred python=3.11 -y
conda activate stockpred
pip install -r requirements.txt
```

### Run the dashboard
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

> First run installs/imports heavy libraries (xgboost, sklearn) — the very first `python app.py` can take 30–60 seconds to start. This is normal, not a hang.

---

## 🖱️ Using the dashboard

1. On the **Watchlist** page, type a ticker (yfinance format — Indian NSE stocks need the `.NS` suffix, e.g. `RELIANCE.NS`, `TCS.NS`, `INFY.NS`; US stocks don't, e.g. `AAPL`, `MSFT`) and click **Run pipeline**
2. Watch the live stepper: Ingestion → Transformation → Training → Backtesting
3. Once done, the stock's card shows its best model, ROC-AUC, and backtest return
4. Click a card to see the full model comparison table and equity curve chart
5. Visit `/predict/<TICKER>` for that stock's next-day direction signal

You can track and compare as many stocks as you like — each trains independently in the background.

---

## 📊 Honest results & limitations

This project deliberately documents its own limitations rather than overselling them:

- **Next-day direction prediction from technical indicators alone is close to a coin flip.** Across models tested, ROC-AUC typically lands around **0.50** — i.e. near-random. This isn't a bug; it reflects how efficient short-term price movements genuinely are.
- The baseline (`DummyClassifier`, always predicts the majority class) is included in every report specifically so the "smart" models can be honestly judged against it — a model that doesn't beat the baseline isn't adding value.
- Backtest outperformance on a **small held-out test window** (a few dozen to ~100 trades) can easily be sample noise rather than genuine skill, especially when the underlying model's ROC-AUC is near 0.50. Treat backtest results as **directional evidence**, not proof of an edge — testing across multiple time periods would strengthen any claim.
- Real trading also involves transaction costs, slippage, and taxes, none of which are modeled here.

### Possible directions to genuinely improve on this baseline
- Reframe the target: predict multi-day direction (3–5 days) instead of daily, or only predict on days with large expected moves (threshold-based)
- Add non-technical signals: news/sentiment, macro indicators, sector/index correlation
- Use `TimeSeriesSplit` walk-forward validation instead of a single train/test split
- Hyperparameter tuning (GridSearchCV / Optuna)

---

## 🛠️ Tech stack

- **ML**: scikit-learn, XGBoost, `ta` (technical analysis indicators)
- **Data**: pandas, numpy, yfinance
- **Backend**: Flask
- **Visualization**: matplotlib

---

## 🔧 Troubleshooting

**"No data found for ticker"** — usually one of:
1. yfinance version outdated → `pip install -U yfinance`
2. Yahoo Finance is temporarily rate-limiting → wait a few minutes and retry
3. Network/DNS issue on your machine (check `nslookup query1.finance.yahoo.com`) — try a different network, disable VPN/proxy, or set DNS to `8.8.8.8`

**App seems to hang on first run** — it's importing pandas/sklearn/xgboost for the first time, which can take up to a minute depending on your machine/antivirus. Wait it out; subsequent runs are fast.

---

## 👤 Author

Tanmay Nagare
