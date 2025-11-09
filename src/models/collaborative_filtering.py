import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
import pickle
from pathlib import Path

try:
    from implicit.als import AlternatingLeastSquares
    from scipy.sparse import csr_matrix
    IMPLICIT_AVAILABLE = True
except ImportError:
    IMPLICIT_AVAILABLE = False
    print("Implicit library not available.")


class CollaborativeFilteringModel:
    
    def __init__(self, config: dict):
        self.config = config
        self.cf_config = config['models']['collaborative_filtering']
        self.algorithm = 'ALS'
        
        self.model = None
        self.user_id_map = {}
        self.product_id_map = {}
        self.user_id_reverse_map = {}
        self.product_id_reverse_map = {}
        self.user_item_matrix = None
    
    def prepare_data(self, interactions_df: pd.DataFrame) -> pd.DataFrame:
        event_weights = {
            'view': 1.0,
            'add_to_cart': 2.0,
            'purchase': 3.0
        }
        
        df = interactions_df.copy()
        df['rating'] = df['event_type'].map(event_weights)
        ratings_df = df.groupby(['user_id', 'product_id'])['rating'].sum().reset_index()
        ratings_df['rating'] = ratings_df['rating'].clip(upper=5.0)
        return ratings_df
    
    def train(self, interactions_df: pd.DataFrame):
        ratings_df = self.prepare_data(interactions_df)
        print(f"Training ALS model on {len(ratings_df)} interactions...")
        
        if IMPLICIT_AVAILABLE:
            self._train_als(ratings_df)
            print("Collaborative filtering model trained successfully")
        else:
            print("Implicit library not available")
    
    def _train_als(self, ratings_df: pd.DataFrame):
        if not IMPLICIT_AVAILABLE:
            print("Implicit library not available")
            return
        
        unique_users = ratings_df['user_id'].unique()
        unique_products = ratings_df['product_id'].unique()
        
        self.user_id_map = {uid: idx for idx, uid in enumerate(unique_users)}
        self.product_id_map = {pid: idx for idx, pid in enumerate(unique_products)}
        self.user_id_reverse_map = {idx: uid for uid, idx in self.user_id_map.items()}
        self.product_id_reverse_map = {idx: pid for pid, idx in self.product_id_map.items()}
        
        ratings_df['user_idx'] = ratings_df['user_id'].map(self.user_id_map)
        ratings_df['product_idx'] = ratings_df['product_id'].map(self.product_id_map)
        
        user_item_matrix = csr_matrix(
            (ratings_df['rating'], (ratings_df['user_idx'], ratings_df['product_idx'])),
            shape=(len(unique_users), len(unique_products))
        )
        
        self.model = AlternatingLeastSquares(
            factors=self.cf_config.get('n_factors', 100),
            regularization=self.cf_config.get('reg_all', 0.01),
            iterations=self.cf_config.get('n_epochs', 20),
            random_state=self.cf_config.get('random_state', 42)
        )
        self.model.fit(user_item_matrix)
        self.user_item_matrix = user_item_matrix
    
    def predict(self, user_id: str, product_id: str) -> float:
        if not IMPLICIT_AVAILABLE or self.model is None:
            return 0.0
            
        if user_id not in self.user_id_map or product_id not in self.product_id_map:
            return 0.0
        
        user_idx = self.user_id_map[user_id]
        product_idx = self.product_id_map[product_id]
        score = self.model.user_factors[user_idx].dot(self.model.item_factors[product_idx])
        return float(score)
    
    def recommend_for_user(self, user_id: str, n: int = 10, 
                          exclude_products: Optional[List[str]] = None) -> List[Tuple[str, float]]:
        if not IMPLICIT_AVAILABLE or self.model is None:
            return []
            
        if user_id not in self.user_id_map:
            return []
        
        user_idx = self.user_id_map[user_id]
        
        ids, scores = self.model.recommend(
            user_idx,
            self.user_item_matrix[user_idx],
            N=n + (len(exclude_products) if exclude_products else 0),
            filter_already_liked_items=True
        )
        
        recommendations = []
        for idx, score in zip(ids, scores):
            product_id = self.product_id_reverse_map[idx]
            if not exclude_products or product_id not in exclude_products:
                recommendations.append((product_id, float(score)))
                if len(recommendations) >= n:
                    break
        
        return recommendations
    
    def get_similar_products(self, product_id: str, n: int = 10) -> List[Tuple[str, float]]:
        if not IMPLICIT_AVAILABLE or self.model is None:
            return []
            
        if product_id not in self.product_id_map:
            return []
        
        product_idx = self.product_id_map[product_id]
        ids, scores = self.model.similar_items(product_idx, N=n+1)
        
        similar = []
        for idx, score in zip(ids, scores):
            pid = self.product_id_reverse_map[idx]
            if pid != product_id:
                similar.append((pid, float(score)))
        
        return similar[:n]
    
    def save(self, path: str):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        with open(path / 'cf_model.pkl', 'wb') as f:
            pickle.dump({
                'model': self.model,
                'algorithm': self.algorithm,
                'user_id_map': self.user_id_map,
                'product_id_map': self.product_id_map,
                'user_id_reverse_map': self.user_id_reverse_map,
                'product_id_reverse_map': self.product_id_reverse_map,
                'user_item_matrix': self.user_item_matrix
            }, f)
        
        print(f"CF model saved to {path}")
    
    def load(self, path: str):
        path = Path(path)
        
        with open(path / 'cf_model.pkl', 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.algorithm = data['algorithm']
        self.user_id_map = data['user_id_map']
        self.product_id_map = data['product_id_map']
        self.user_id_reverse_map = data['user_id_reverse_map']
        self.product_id_reverse_map = data['product_id_reverse_map']
        self.user_item_matrix = data.get('user_item_matrix', None)
        
        print(f"CF model loaded from {path}")
