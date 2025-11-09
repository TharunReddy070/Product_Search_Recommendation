import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
import pickle
from pathlib import Path

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("LightGBM not available.")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available.")

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score


class HybridRankingModel:
    
    def __init__(self, config: dict):
        self.config = config
        self.ranking_config = config['models']['ranking']
        self.model_type = self.ranking_config.get('model_type', 'lightgbm')
        self.model = None
        self.feature_names = None
    
    def create_training_data(self, products_df: pd.DataFrame, users_df: pd.DataFrame,
                            interactions_df: pd.DataFrame, product_embeddings: np.ndarray,
                            user_embeddings: np.ndarray, cf_model: Optional[object] = None) -> pd.DataFrame:
        print("Creating training data for ranking model...")
        
        positive_samples = interactions_df.copy()
        positive_samples['label'] = 1
        
        print("Generating negative samples...")
        negative_samples = self._generate_negative_samples(interactions_df, products_df, ratio=2)
        
        training_data = pd.concat([positive_samples, negative_samples], ignore_index=True)
        
        print("Adding features...")
        training_data = self._add_features(training_data, products_df, users_df, 
                                          product_embeddings, user_embeddings, cf_model)
        
        training_data = training_data.dropna()
        print(f"Training data created: {len(training_data)} samples ({positive_samples['label'].sum()} positive)")
        return training_data
    
    def _generate_negative_samples(self, interactions_df: pd.DataFrame, 
                                   products_df: pd.DataFrame, ratio: int = 2) -> pd.DataFrame:
        negative_samples = []
        user_ids = interactions_df['user_id'].unique()
        product_ids = products_df['product_id'].tolist()
        user_interactions = interactions_df.groupby('user_id')['product_id'].apply(set).to_dict()
        num_negatives = len(interactions_df) * ratio
        
        for _ in range(num_negatives):
            user_id = np.random.choice(user_ids)
            interacted = user_interactions.get(user_id, set())
            non_interacted = list(set(product_ids) - interacted)
            
            if non_interacted:
                product_id = np.random.choice(non_interacted)
                negative_samples.append({
                    'user_id': user_id,
                    'product_id': product_id,
                    'event_type': 'none',
                    'label': 0,
                    'search_query': ''
                })
        
        return pd.DataFrame(negative_samples)
    
    def _add_features(self, data: pd.DataFrame, products_df: pd.DataFrame,
                     users_df: pd.DataFrame, product_embeddings: np.ndarray,
                     user_embeddings: np.ndarray, cf_model: Optional[object] = None) -> pd.DataFrame:
        df = data.copy()
        
        product_features = products_df[['product_id', 'price', 'rating', 'num_reviews',
                                       'total_interactions', 'view_count', 'purchase_count',
                                       'product_age_days', 'category', 'brand']].copy()
        df = df.merge(product_features, on='product_id', how='left')
        
        user_features = users_df[['user_id', 'age', 'recency_days', 'purchase_frequency',
                                  'total_interactions', 'avg_price_point']].copy()
        user_features = user_features.rename(columns={'total_interactions': 'user_total_interactions'})
        df = df.merge(user_features, on='user_id', how='left')
        
        user_product_sim = self._calculate_user_product_similarity(
            df, user_embeddings, product_embeddings, users_df, products_df
        )
        df['user_product_similarity'] = user_product_sim
        
        if cf_model:
            cf_scores = []
            for _, row in df.iterrows():
                try:
                    score = cf_model.predict(row['user_id'], row['product_id'])
                    cf_scores.append(score)
                except:
                    cf_scores.append(0.0)
            df['cf_score'] = cf_scores
        else:
            df['cf_score'] = 0.0
        
        df['price_diff'] = np.abs(df['price'] - df['avg_price_point'])
        df['price_ratio'] = df['price'] / (df['avg_price_point'] + 1)
        df['popularity_score'] = df['total_interactions'] / (df['total_interactions'].max() + 1)
        df['purchase_rate'] = df['purchase_count'] / (df['view_count'] + 1)
        df['category_encoded'] = df['category'].astype('category').cat.codes
        df['brand_encoded'] = df['brand'].astype('category').cat.codes
        
        return df
    
    def _calculate_user_product_similarity(self, df: pd.DataFrame, user_embeddings: np.ndarray,
                                          product_embeddings: np.ndarray, users_df: pd.DataFrame,
                                          products_df: pd.DataFrame) -> np.ndarray:
        from sklearn.metrics.pairwise import cosine_similarity
        
        user_id_to_idx = {uid: idx for idx, uid in enumerate(users_df['user_id'])}
        product_id_to_idx = {pid: idx for idx, pid in enumerate(products_df['product_id'])}
        
        similarities = []
        for _, row in df.iterrows():
            user_idx = user_id_to_idx.get(row['user_id'])
            product_idx = product_id_to_idx.get(row['product_id'])
            
            if user_idx is not None and product_idx is not None:
                user_emb = user_embeddings[user_idx].reshape(1, -1)
                product_emb = product_embeddings[product_idx].reshape(1, -1)
                sim = cosine_similarity(user_emb, product_emb)[0][0]
                similarities.append(sim)
            else:
                similarities.append(0.0)
        
        return np.array(similarities)
    
    def train(self, training_data: pd.DataFrame, val_data: Optional[pd.DataFrame] = None):
        feature_columns = [
            'price', 'rating', 'num_reviews', 'total_interactions',
            'view_count', 'purchase_count', 'product_age_days',
            'age', 'recency_days', 'purchase_frequency', 'user_total_interactions',
            'avg_price_point', 'user_product_similarity', 'cf_score',
            'price_diff', 'price_ratio', 'popularity_score', 'purchase_rate',
            'category_encoded', 'brand_encoded'
        ]
        
        feature_columns = [f for f in feature_columns if f in training_data.columns]
        self.feature_names = feature_columns
        
        X_train = training_data[feature_columns]
        y_train = training_data['label']
        
        if val_data is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
            )
        else:
            X_val = val_data[feature_columns]
            y_val = val_data['label']
        
        print(f"Training {self.model_type} ranking model...")
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        print(f"Features: {len(feature_columns)}")
        
        if self.model_type == 'lightgbm' and LIGHTGBM_AVAILABLE:
            self._train_lightgbm(X_train, y_train, X_val, y_val)
        elif self.model_type == 'xgboost' and XGBOOST_AVAILABLE:
            self._train_xgboost(X_train, y_train, X_val, y_val)
        else:
            print(f"Model type {self.model_type} not available")
            return
        
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        
        train_auc = roc_auc_score(y_train, train_pred)
        val_auc = roc_auc_score(y_val, val_pred)
        
        print(f"Training AUC: {train_auc:.4f}")
        print(f"Validation AUC: {val_auc:.4f}")
        
        if hasattr(self.model, 'feature_importances_'):
            importances = pd.DataFrame({
                'feature': feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\nTop 10 Feature Importances:")
            print(importances.head(10).to_string(index=False))
    
    def _train_lightgbm(self, X_train, y_train, X_val, y_val):
        params = self.ranking_config.get('params', {})
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        self.model = lgb.train(
            params, train_data, valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=10), lgb.log_evaluation(period=10)]
        )
    
    def _train_xgboost(self, X_train, y_train, X_val, y_val):
        params = self.ranking_config.get('params', {})
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        
        self.model = xgb.train(
            params, dtrain, evals=[(dval, 'validation')],
            early_stopping_rounds=10, verbose_eval=10
        )
    
    def rank(self, candidates_df: pd.DataFrame, user_id: str, products_df: pd.DataFrame,
             users_df: pd.DataFrame, product_embeddings: np.ndarray, user_embeddings: np.ndarray,
             cf_model: Optional[object] = None) -> pd.DataFrame:
        ranking_data = candidates_df.copy()
        ranking_data['user_id'] = user_id
        
        ranking_data = self._add_features(ranking_data, products_df, users_df,
                                         product_embeddings, user_embeddings, cf_model)
        
        X = ranking_data[self.feature_names]
        
        if self.model_type == 'lightgbm':
            scores = self.model.predict(X)
        elif self.model_type == 'xgboost':
            dmatrix = xgb.DMatrix(X)
            scores = self.model.predict(dmatrix)
        else:
            scores = np.zeros(len(X))
        
        ranking_data['ranking_score'] = scores
        ranking_data = ranking_data.sort_values('ranking_score', ascending=False)
        return ranking_data
    
    def save(self, path: str):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        if self.model_type == 'lightgbm':
            self.model.save_model(str(path / 'ranking_model.txt'))
        elif self.model_type == 'xgboost':
            self.model.save_model(str(path / 'ranking_model.json'))
        
        with open(path / 'feature_names.pkl', 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        with open(path / 'ranking_config.pkl', 'wb') as f:
            pickle.dump({'model_type': self.model_type}, f)
        
        print(f"Ranking model saved to {path}")
    
    def load(self, path: str):
        path = Path(path)
        
        with open(path / 'ranking_config.pkl', 'rb') as f:
            config = pickle.load(f)
        self.model_type = config['model_type']
        
        if self.model_type == 'lightgbm':
            self.model = lgb.Booster(model_file=str(path / 'ranking_model.txt'))
        elif self.model_type == 'xgboost':
            self.model = xgb.Booster()
            self.model.load_model(str(path / 'ranking_model.json'))
        
        with open(path / 'feature_names.pkl', 'rb') as f:
            self.feature_names = pickle.load(f)
        
        print(f"Ranking model loaded from {path}")
