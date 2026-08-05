import sys

from src.exception import CustomException
from src.logger import logging

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.backtester import Backtester


class TrainPipeline:
    """
    Orchestration layer: components ko khud kuch nahi pata dusre
    components ke baare mein — sirf train_pipeline unhe sahi order
    mein call karta hai aur ek stage ka output dusre stage ko deta hai.

    Ye separation important hai: agar kal tu data source yfinance se
    kisi API mein badalna chahe, sirf DataIngestion change hoga —
    train_pipeline aur baaki components untouched rahenge.
    """

    def __init__(self, ticker="RELIANCE.NS", start_date="2015-01-01", end_date="2025-01-01"):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date

    def run(self):
        try:
            logging.info(">>>>>> TRAINING PIPELINE STARTED <<<<<<")

            # Stage 1: Ingestion
            ingestion = DataIngestion(ticker=self.ticker)
            train_path, test_path = ingestion.initiate_data_ingestion(
                ticker=self.ticker,
                start_date=self.start_date,
                end_date=self.end_date,
            )

            # Stage 2: Transformation
            transformation = DataTransformation(ticker=self.ticker)
            processed_path = transformation.initiate_data_transformation(train_path, test_path)

            # Stage 3: Model Training
            trainer = ModelTrainer(ticker=self.ticker)
            best_model_name, best_score, report = trainer.initiate_model_trainer(processed_path)

            # Stage 4: Backtesting
            # Runs the saved best model's signals through a realistic
            # long-only simulation vs a buy-and-hold baseline.
            backtester = Backtester(ticker=self.ticker)
            backtest_report = backtester.run_backtest(processed_path)

            logging.info(">>>>>> TRAINING PIPELINE COMPLETED <<<<<<")

            return best_model_name, best_score, report, backtest_report

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainPipeline()
    best_model_name, best_score, report, backtest_report = pipeline.run()

    print("\n" + "=" * 60)
    print("BEST MODEL :", best_model_name)
    print("ROC-AUC    :", best_score)
    print("=" * 60)
    for model_name, metrics in report.items():
        print(f"\n{model_name}")
        for metric, value in metrics.items():
            print(f"{metric:<12}: {value}")

    print("\n" + "=" * 60)
    print("BACKTEST RESULTS (Test Period)")
    print("=" * 60)
    import json
    print(json.dumps(backtest_report, indent=4))
