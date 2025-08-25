import pandas as pd
from .config import Config
from .utils.logger import get_logger

logger = get_logger(__name__)

def load_raw(cfg: Config) -> pd.DataFrame:
    logger.info(f"Loading raw data from {cfg.raw_csv}")
    df = pd.read_csv(cfg.raw_csv)
    logger.info(f"Raw shape: {df.shape}")
    return df
