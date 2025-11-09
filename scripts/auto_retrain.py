import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import time
import hashlib
from datetime import datetime
from src.utils import load_config, setup_logger
from src.data.preprocess import DataPreprocessor
from src.features.feature_engineering import (
    EmbeddingGenerator, ProductFeatureEngineer, 
    UserFeatureEngineer, QueryFeatureEngineer
)
from src.models.semantic_search import SemanticSearchEngine
from src.models.collaborative_filtering import CollaborativeFilteringModel
from src.models.ranking import HybridRankingModel
import pandas as pd
import numpy as np


class AutoRetrainer:
    
    def __init__(self, watch_interval: int = 60):
        self.config = load_config()
        self.logger = setup_logger("auto_retrain")
        self.watch_interval = watch_interval
        self.file_hashes = {}
        
        self.raw_dir = Path(self.config['data']['raw_dir'])
        self.processed_dir = Path(self.config['data']['processed_dir'])
        self.models_dir = Path(self.config['data']['models_dir'])
        
    def get_file_hash(self, filepath: Path) -> str:
        if not filepath.exists():
            return ""
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def check_data_changes(self) -> bool:
        files_to_watch = [
            self.raw_dir / 'products.csv',
            self.raw_dir / 'users.csv',
            self.raw_dir / 'interactions.csv',
        ]
        
        changed = False
        for filepath in files_to_watch:
            current_hash = self.get_file_hash(filepath)
            previous_hash = self.file_hashes.get(str(filepath))
            
            if current_hash != previous_hash:
                self.logger.info(f"Detected change in {filepath.name}")
                self.file_hashes[str(filepath)] = current_hash
                changed = True
        
        return changed
    
    def preprocess_data(self):
        self.logger.info("Preprocessing data...")
        
        products_df = pd.read_csv(self.raw_dir / 'products.csv')
        users_df = pd.read_csv(self.raw_dir / 'users.csv')
        interactions_df = pd.read_csv(self.raw_dir / 'interactions.csv')
        
        preprocessor = DataPreprocessor()
        products_df = preprocessor.clean_products(products_df)
        users_df = preprocessor.clean_users(users_df)
        interactions_df = preprocessor.clean_interactions(interactions_df)
        
        products_df.to_csv(self.processed_dir / 'products_clean.csv', index=False)
        users_df.to_csv(self.processed_dir / 'users_clean.csv', index=False)
        interactions_df.to_csv(self.processed_dir / 'interactions_clean.csv', index=False)
        
        self.logger.info("Data preprocessing complete")
        return products_df, users_df, interactions_df
    
    def engineer_features(self, products_df, users_df, interactions_df):
        self.logger.info("Engineering features...")
        
        embedder = EmbeddingGenerator(
            model_name=self.config['features']['embedding_model']
        )
        
        products_df['text'] = (
            products_df['name'] + ' ' + 
            products_df['category'] + ' ' + 
            products_df['description']
        )
        embeddings = embedder.encode(products_df['text'].tolist())
        
        product_engineer = ProductFeatureEngineer()
        products_df = product_engineer.create_features(products_df)
        
        user_engineer = UserFeatureEngineer()
        users_df = user_engineer.create_features(users_df, interactions_df)
        
        products_df.to_csv(self.processed_dir / 'products_features.csv', index=False)
        users_df.to_csv(self.processed_dir / 'users_features.csv', index=False)
        interactions_df.to_csv(self.processed_dir / 'interactions_features.csv', index=False)
        np.save(self.processed_dir / 'product_embeddings.npy', embeddings)
        
        self.logger.info("Feature engineering complete")
        return products_df, users_df, interactions_df, embeddings
    
    def train_models(self, products_df, users_df, interactions_df, embeddings):
        self.logger.info("Training models...")
        
        # Semantic Search
        semantic_search = SemanticSearchEngine(
            embedding_model=self.config['features']['embedding_model'],
            use_faiss=self.config['models']['semantic_search']['use_faiss']
        )
        semantic_search.fit(
            product_ids=products_df['product_id'].values,
            product_embeddings=embeddings
        )
        semantic_search.save(str(self.models_dir / 'semantic_search'))
        
        # Collaborative Filtering
        cf_model = CollaborativeFilteringModel(
            algorithm=self.config['models']['collaborative_filtering']['algorithm']
        )
        cf_model.train(interactions_df)
        cf_model.save(str(self.models_dir / 'collaborative_filtering'))
        
        # Ranking Model
        ranking_model = HybridRankingModel(
            model_type=self.config['models']['ranking']['model_type'],
            params=self.config['models']['ranking']['params']
        )
        
        products_df = pd.read_csv(self.processed_dir / 'products_features.csv')
        users_df = pd.read_csv(self.processed_dir / 'users_features.csv')
        interactions_df = pd.read_csv(self.processed_dir / 'interactions_features.csv')
        
        ranking_model.train(interactions_df, products_df, users_df)
        ranking_model.save(str(self.models_dir / 'ranking'))
        
        self.logger.info("Model training complete")
    
    def full_retrain(self):
        start_time = time.time()
        self.logger.info("="*60)
        self.logger.info(f"Starting full retrain at {datetime.now()}")
        
        try:
            products_df, users_df, interactions_df = self.preprocess_data()
            products_df, users_df, interactions_df, embeddings = self.engineer_features(
                products_df, users_df, interactions_df
            )
            self.train_models(products_df, users_df, interactions_df, embeddings)
            
            elapsed = time.time() - start_time
            self.logger.info(f"Retrain complete in {elapsed:.2f}s")
            self.logger.info("="*60)
            return True
            
        except Exception as e:
            self.logger.error(f"Retrain failed: {str(e)}")
            return False
    
    def watch(self):
        self.logger.info("Starting auto-retrain watcher...")
        self.logger.info(f"Watching directory: {self.raw_dir}")
        self.logger.info(f"Check interval: {self.watch_interval}s")
        
        self.check_data_changes()
        
        while True:
            time.sleep(self.watch_interval)
            
            if self.check_data_changes():
                self.logger.info("Data changes detected - triggering retrain")
                self.full_retrain()
            else:
                self.logger.debug("No changes detected")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=int, default=60, 
                       help='Watch interval in seconds (default: 60)')
    parser.add_argument('--once', action='store_true',
                       help='Run once and exit (no watching)')
    args = parser.parse_args()
    
    retrainer = AutoRetrainer(watch_interval=args.interval)
    
    if args.once:
        retrainer.full_retrain()
    else:
        retrainer.watch()
