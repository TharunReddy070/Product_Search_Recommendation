import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
import pickle
from pathlib import Path
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("FAISS not available. Using sklearn for similarity search.")

from sklearn.metrics.pairwise import cosine_similarity


class SemanticSearchEngine:
    
    def __init__(self, config: dict, use_faiss: bool = None):
        self.config = config
        self.use_faiss = use_faiss if use_faiss is not None else (
            config['models']['semantic_search'].get('use_faiss', False) and FAISS_AVAILABLE
        )
        
        self.product_embeddings = None
        self.product_ids = None
        self.faiss_index = None
        self.embedding_dim = None
    
    def build_index(self, product_embeddings: np.ndarray, product_ids: np.ndarray):
        self.product_embeddings = product_embeddings.astype(np.float32)
        self.product_ids = product_ids
        self.embedding_dim = product_embeddings.shape[1]
        
        if self.use_faiss:
            print("Building FAISS index...")
            faiss.normalize_L2(self.product_embeddings)
            
            index_type = self.config['models']['semantic_search'].get('faiss_index_type', 'IndexFlatIP')
            
            if index_type == 'IndexFlatIP':
                self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
            else:
                self.faiss_index = faiss.IndexFlatL2(self.embedding_dim)
            
            self.faiss_index.add(self.product_embeddings)
            print(f"FAISS index built with {self.faiss_index.ntotal} products")
        else:
            print("Using sklearn for similarity search")
    
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> Tuple[List[str], List[float]]:
        query_embedding = query_embedding.astype(np.float32)
        
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if self.use_faiss:
            faiss.normalize_L2(query_embedding)
            scores, indices = self.faiss_index.search(query_embedding, top_k)
            product_ids = [self.product_ids[idx] for idx in indices[0]]
            scores = scores[0].tolist()
        else:
            similarities = cosine_similarity(query_embedding, self.product_embeddings)[0]
            top_indices = np.argsort(similarities)[::-1][:top_k]
            product_ids = [self.product_ids[idx] for idx in top_indices]
            scores = similarities[top_indices].tolist()
        
        return product_ids, scores
    
    def batch_search(self, query_embeddings: np.ndarray, top_k: int = 10) -> List[Tuple[List[str], List[float]]]:
        results = []
        query_embeddings = query_embeddings.astype(np.float32)
        
        if self.use_faiss:
            faiss.normalize_L2(query_embeddings)
            scores, indices = self.faiss_index.search(query_embeddings, top_k)
            
            for i in range(len(query_embeddings)):
                product_ids = [self.product_ids[idx] for idx in indices[i]]
                result_scores = scores[i].tolist()
                results.append((product_ids, result_scores))
        else:
            for query_emb in query_embeddings:
                product_ids, scores = self.search(query_emb, top_k)
                results.append((product_ids, scores))
        
        return results
    
    def save(self, path: str):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        
        np.save(path / 'product_embeddings.npy', self.product_embeddings)
        np.save(path / 'product_ids.npy', self.product_ids)
        
        if self.use_faiss and self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(path / 'faiss_index.bin'))
        
        config_to_save = {
            'use_faiss': self.use_faiss,
            'embedding_dim': self.embedding_dim
        }
        
        with open(path / 'search_engine_config.pkl', 'wb') as f:
            pickle.dump(config_to_save, f)
        
        print(f"Search engine saved to {path}")
    
    def load(self, path: str):
        path = Path(path)
        
        with open(path / 'search_engine_config.pkl', 'rb') as f:
            saved_config = pickle.load(f)
        
        self.use_faiss = saved_config['use_faiss']
        self.embedding_dim = saved_config['embedding_dim']
        
        self.product_embeddings = np.load(path / 'product_embeddings.npy')
        self.product_ids = np.load(path / 'product_ids.npy', allow_pickle=True)
        
        if self.use_faiss:
            if FAISS_AVAILABLE:
                self.faiss_index = faiss.read_index(str(path / 'faiss_index.bin'))
                print(f"Loaded FAISS index with {self.faiss_index.ntotal} products")
            else:
                print("Warning: FAISS not available, falling back to sklearn")
                self.use_faiss = False
        
        print(f"Search engine loaded from {path}")


class HybridSearchEngine:
    
    def __init__(self, semantic_search: SemanticSearchEngine, products_df: pd.DataFrame):
        self.semantic_search = semantic_search
        self.products_df = products_df
        self.product_lookup = products_df.set_index('product_id').to_dict('index')
    
    def search(self, query_embedding: np.ndarray, top_k: int = 10,
               filters: Optional[dict] = None, boost_popularity: bool = True) -> pd.DataFrame:
        retrieve_k = top_k * 5 if filters else top_k
        product_ids, semantic_scores = self.semantic_search.search(query_embedding, retrieve_k)
        
        results = pd.DataFrame({
            'product_id': product_ids,
            'semantic_score': semantic_scores
        })
        
        results = results.merge(self.products_df, on='product_id', how='left')
        
        if filters:
            for key, value in filters.items():
                if key == 'category' and value:
                    results = results[results['category'] == value]
                elif key == 'price_min' and value:
                    results = results[results['price'] >= value]
                elif key == 'price_max' and value:
                    results = results[results['price'] <= value]
                elif key == 'min_rating' and value:
                    results = results[results['rating'] >= value]
        
        if boost_popularity and 'total_interactions' in results.columns:
            results['semantic_score_norm'] = (
                (results['semantic_score'] - results['semantic_score'].min()) /
                (results['semantic_score'].max() - results['semantic_score'].min() + 1e-10)
            )
            
            results['popularity_score_norm'] = (
                (results['total_interactions'] - results['total_interactions'].min()) /
                (results['total_interactions'].max() - results['total_interactions'].min() + 1e-10)
            )
            
            results['final_score'] = 0.7 * results['semantic_score_norm'] + 0.3 * results['popularity_score_norm']
            results = results.sort_values('final_score', ascending=False)
        else:
            results['final_score'] = results['semantic_score']
        
        return results.head(top_k)
