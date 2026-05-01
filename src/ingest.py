import pandas as pd
from src.logger import get_logger

logger = get_logger()

def load_data(path):
    df = pd.read_parquet(path)
    logger.info(f"Loaded data with shape {df.shape}")
    return df