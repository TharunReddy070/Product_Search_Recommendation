import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, setup_logger
from src.data import generate_all_data
from src.data.preprocess import DataPreprocessor


def main():
    config = load_config()
    logger = setup_logger(config)
    
    logger.info("Starting data generation...")
    
    logger.info("Generating synthetic data...")
    products_df, users_df, interactions_df, queries_df = generate_all_data(config, save=True)
    
    logger.info(f"Generated:")
    logger.info(f"  - {len(products_df)} products")
    logger.info(f"  - {len(users_df)} users")
    logger.info(f"  - {len(interactions_df)} interactions")
    logger.info(f"  - {len(queries_df)} queries")
    
    logger.info("Preprocessing data...")
    preprocessor = DataPreprocessor(config)
    
    products_df, users_df, interactions_df, queries_df = preprocessor.preprocess_all(
        products_df, users_df, interactions_df, queries_df, save=True
    )
    
    logger.info("Data generation and preprocessing completed successfully!")
    logger.info(f"Raw data saved to: {config['data']['raw_dir']}")
    logger.info(f"Processed data saved to: {config['data']['processed_dir']}")


if __name__ == "__main__":
    main()
