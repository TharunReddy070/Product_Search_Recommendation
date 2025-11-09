import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from sentence_transformers import SentenceTransformer
import pickle
from pathlib import Path


class EmbeddingGenerator:
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', device: str = 'cpu'):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def encode(self, texts: list, batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings
    
    def save(self, path: str):
        info = {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim
        }
        with open(path, 'wb') as f:
            pickle.dump(info, f)
    
    @classmethod
    def load(cls, path: str):
        with open(path, 'rb') as f:
            info = pickle.load(f)
        return cls(model_name=info['model_name'])


class ProductFeatureEngineer:
    
    def __init__(self, config: dict):
        self.config = config
        self.embedding_model = None
    
    def create_embeddings(self, products_df: pd.DataFrame) -> np.ndarray:
        if self.embedding_model is None:
            self.embedding_model = EmbeddingGenerator(
                model_name=self.config['features']['embedding_model']
            )
        
        texts = products_df['text_for_embedding'].tolist()
        print(f"Generating embeddings for {len(texts)} products...")
        embeddings = self.embedding_model.encode(texts)
        return embeddings
    
    def create_categorical_features(self, products_df: pd.DataFrame) -> pd.DataFrame:
        df = products_df.copy()
        
        category_dummies = pd.get_dummies(df['category'], prefix='cat')
        df = pd.concat([df, category_dummies], axis=1)
        
        price_cat_dummies = pd.get_dummies(df['price_category'], prefix='price_cat')
        df = pd.concat([df, price_cat_dummies], axis=1)
        
        df['brand_encoded'] = df['brand'].astype('category').cat.codes
        return df
    
    def create_popularity_features(self, products_df: pd.DataFrame, 
                                   interactions_df: pd.DataFrame) -> pd.DataFrame:
        df = products_df.copy()
        
        view_counts = interactions_df[interactions_df['event_type'] == 'view'].groupby('product_id').size()
        cart_counts = interactions_df[interactions_df['event_type'] == 'add_to_cart'].groupby('product_id').size()
        purchase_counts = interactions_df[interactions_df['event_type'] == 'purchase'].groupby('product_id').size()
        
        df['view_count'] = df['product_id'].map(view_counts).fillna(0)
        df['cart_count'] = df['product_id'].map(cart_counts).fillna(0)
        df['purchase_count'] = df['product_id'].map(purchase_counts).fillna(0)
        df['total_interactions'] = df['view_count'] + df['cart_count'] + df['purchase_count']
        
        df['cart_conversion'] = np.where(
            df['view_count'] > 0,
            df['cart_count'] / df['view_count'],
            0
        )
        df['purchase_conversion'] = np.where(
            df['cart_count'] > 0,
            df['purchase_count'] / df['cart_count'],
            0
        )
        return df


class UserFeatureEngineer:
    
    def __init__(self, config: dict):
        self.config = config
    
    def create_rfm_features(self, users_df: pd.DataFrame, 
                           interactions_df: pd.DataFrame) -> pd.DataFrame:
        df = users_df.copy()
        
        interactions_df['timestamp'] = pd.to_datetime(interactions_df['timestamp'])
        current_date = interactions_df['timestamp'].max()
        
        last_interaction = interactions_df.groupby('user_id')['timestamp'].max()
        df['recency_days'] = df['user_id'].map(
            lambda x: (current_date - last_interaction.get(x, current_date)).days
            if x in last_interaction.index else 999
        )
        
        purchase_freq = interactions_df[
            interactions_df['event_type'] == 'purchase'
        ].groupby('user_id').size()
        df['purchase_frequency'] = df['user_id'].map(purchase_freq).fillna(0)
        
        total_interactions = interactions_df.groupby('user_id').size()
        df['total_interactions'] = df['user_id'].map(total_interactions).fillna(0)
        
        df['recency_score'] = pd.qcut(
            df['recency_days'], 
            q=self.config['features'].get('rfm_quantiles', 5),
            labels=[5, 4, 3, 2, 1],
            duplicates='drop'
        )
        
        df['frequency_score'] = pd.qcut(
            df['purchase_frequency'].rank(method='first'),
            q=self.config['features'].get('rfm_quantiles', 5),
            labels=[1, 2, 3, 4, 5],
            duplicates='drop'
        )
        return df
    
    def create_preference_features(self, users_df: pd.DataFrame,
                                   interactions_df: pd.DataFrame,
                                   products_df: pd.DataFrame) -> pd.DataFrame:
        df = users_df.copy()
        
        interactions_with_products = interactions_df.merge(
            products_df[['product_id', 'category', 'price', 'brand']],
            on='product_id',
            how='left'
        )
        
        user_categories = interactions_with_products.groupby(
            ['user_id', 'category']
        ).size().reset_index(name='count')
        
        preferred_category = user_categories.loc[
            user_categories.groupby('user_id')['count'].idxmax()
        ][['user_id', 'category']].rename(columns={'category': 'preferred_category'})
        
        df = df.merge(preferred_category, on='user_id', how='left')
        
        user_avg_price = interactions_with_products.groupby('user_id')['price'].mean()
        df['avg_price_point'] = df['user_id'].map(user_avg_price).fillna(0)
        
        df['price_preference'] = pd.cut(
            df['avg_price_point'],
            bins=self.config['features']['price_bins'],
            labels=self.config['features']['price_labels']
        )
        
        user_brands = interactions_with_products.groupby(
            ['user_id', 'brand']
        ).size().reset_index(name='count')
        
        preferred_brand = user_brands.loc[
            user_brands.groupby('user_id')['count'].idxmax()
        ][['user_id', 'brand']].rename(columns={'brand': 'preferred_brand'})
        
        df = df.merge(preferred_brand, on='user_id', how='left')
        return df
    
    def create_user_embeddings(self, users_df: pd.DataFrame,
                              interactions_df: pd.DataFrame,
                              product_embeddings: np.ndarray,
                              products_df: pd.DataFrame) -> np.ndarray:
        product_id_to_idx = {pid: idx for idx, pid in enumerate(products_df['product_id'])}
        user_embeddings = []
        
        for user_id in users_df['user_id']:
            user_purchases = interactions_df[
                (interactions_df['user_id'] == user_id) &
                (interactions_df['event_type'] == 'purchase')
            ]['product_id'].unique()
            
            if len(user_purchases) > 0:
                purchase_indices = [
                    product_id_to_idx[pid] for pid in user_purchases 
                    if pid in product_id_to_idx
                ]
                
                if purchase_indices:
                    user_emb = product_embeddings[purchase_indices].mean(axis=0)
                else:
                    user_emb = np.zeros(product_embeddings.shape[1])
            else:
                user_emb = np.zeros(product_embeddings.shape[1])
            
            user_embeddings.append(user_emb)
        
        return np.array(user_embeddings)


class QueryFeatureEngineer:
    
    def __init__(self, config: dict):
        self.config = config
        self.embedding_model = None
    
    def create_embeddings(self, queries: list) -> np.ndarray:
        if self.embedding_model is None:
            self.embedding_model = EmbeddingGenerator(
                model_name=self.config['features']['embedding_model']
            )
        
        print(f"Generating embeddings for {len(queries)} queries...")
        embeddings = self.embedding_model.encode(queries)
        return embeddings
    
    def create_query_features(self, queries_df: pd.DataFrame) -> pd.DataFrame:
        df = queries_df.copy()
        
        df['num_words'] = df['query_text'].str.split().str.len()
        df['num_chars'] = df['query_text'].str.len()
        df['avg_word_length'] = df['num_chars'] / df['num_words']
        df['has_numbers'] = df['query_text'].str.contains(r'\d').astype(int)
        return df
