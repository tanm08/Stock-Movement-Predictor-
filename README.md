# Stock Movement Predictor

A Flask research dashboard for comparing seven classifiers on multi-session stock price movements. Choose a ticker, date range, swing horizon and confidence threshold, then run the pipeline to fetch market data, train models and generate a backtest. A new run replaces the previous run's local artifacts.

## Run locally

Use Python 3.11 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and select **Run Pipeline**. Training and live prediction require Yahoo Finance connectivity. The dashboard can open before training. The repository includes the source and templates. Models, downloaded prices, logs and plots are generated locally.

## Verification

After training, run `python -m unittest discover -s tests -v`. Several tests expect generated artifacts and three prediction checks can request live prices. For a WSGI host the existing Procfile starts Gunicorn with one worker because run status and job locking live in process memory.

## Interpreting the experiment

The target distinguishes upward and downward swings beyond a noise threshold. Reported conditional accuracy describes a subset of observations. The current backtest drops dates using realized future moves, which changes the trading calendar. The candidate models are ranked on the same holdout used for reporting. Before citing returns or predictive performance, select the model on an earlier validation period, leave a horizon-sized gap at split boundaries, and evaluate on all eligible sessions of a separate final period.

The live prediction screen uses fixed conviction cutoffs and some fixed horizon text. A run with custom settings can disagree with the live display.
