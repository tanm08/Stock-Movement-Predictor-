import os
import sys
from datetime import datetime

# Add project root to sys.path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.exception import CustomException
from src.logger import logging

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.backtester import Backtester


class TrainPipeline:
    def __init__(
        self,
        ticker="RELIANCE.NS",
        start_date="2015-01-01",
        end_date=None,
        swing_horizon=3,
        confidence_threshold=0.55,
    ):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.swing_horizon = swing_horizon
        self.confidence_threshold = confidence_threshold

    def run(self):
        try:
            logging.info(">>>>>> QUANTITATIVE SNIPER TRAINING PIPELINE STARTED <<<<<<")

            # Stage 1: Multi-Asset Ingestion
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion(
                ticker=self.ticker,
                start_date=self.start_date,
                end_date=self.end_date,
            )

            # Stage 2: 3-Day Swing & Noise-Filtered Transformation
            transformation = DataTransformation(swing_horizon=self.swing_horizon)
            processed_path = transformation.initiate_data_transformation(train_path, test_path)

            # Stage 3: Model Training with Sniper Evaluation
            trainer = ModelTrainer(confidence_threshold=self.confidence_threshold)
            best_model_name, best_score, report = trainer.initiate_model_trainer(processed_path)

            # Stage 4: Sniper Backtesting
            backtester = Backtester(confidence_threshold=self.confidence_threshold)
            backtest_report = backtester.run_backtest(processed_path)

            logging.info(">>>>>> QUANTITATIVE SNIPER TRAINING PIPELINE COMPLETED <<<<<<")

            return best_model_name, best_score, report, backtest_report

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainPipeline()
    best_name, best_score, rep, b_rep = pipeline.run()
    print("BEST MODEL :", best_name, "| SNIPER SCORE:", best_score)
    import json
    print(json.dumps(b_rep, indent=4))