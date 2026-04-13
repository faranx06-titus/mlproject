import os
import sys
import pandas as pd

from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


#  Config class → just stores file paths
@dataclass
class DataIngestionConfig:
    train_path: str = os.path.join("artifacts", "train.csv")
    test_path: str = os.path.join("artifacts", "test.csv")
    raw_path: str = os.path.join("artifacts", "data.csv")


#  Main ingestion class
class DataIngestion:

    def __init__(self):
        self.config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        try:
            logging.info("Starting data ingestion")

            # 1. Load dataset
            df = pd.read_csv("notebook/data/students.csv")
            logging.info("Dataset loaded successfully")

            # 2. Create artifacts folder
            os.makedirs(os.path.dirname(self.config.train_path), exist_ok=True)

            # 3. Save raw data
            df.to_csv(self.config.raw_path, index=False)
            logging.info("Raw data saved")

            # 4. Train-test split
            train_df, test_df = train_test_split(
                df, test_size=0.2, random_state=42
            )

            # 5. Save split data
            train_df.to_csv(self.config.train_path, index=False)
            test_df.to_csv(self.config.test_path, index=False)

            logging.info("Train-test split completed")

            return self.config.train_path, self.config.test_path

        except Exception as e:
            raise CustomException(e, sys)


#  Run file directly
if __name__ == "__main__":
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    print("Train file:", train_path)
    print("Test file:", test_path)