from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils import load_config
from src.features import EmbeddingGenerator
from src.models import SemanticSearchEngine, CollaborativeFilteringModel, HybridRankingModel
from src.api.endpoints import upload

app = FastAPI(
    title="Hyper-Personalized Product Search & Recommendation API",
    description="API for semantic search and personalized product recommendations",
    version="1.0.0"
)

app.include_router(upload.router, prefix="/data", tags=["Data Upload"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = None
embedding_generator = None
semantic_search = None
cf_model = None
ranking_model = None
products_df = None
users_df = None
product_embeddings = None
user_embeddings = None


class SearchRequest(BaseModel):
    user_id: str = Field(..., description="User ID")
    query: str = Field(..., description="Search query text")
    top_k: int = Field(10, description="Number of results to return", ge=1, le=100)
    filters: Optional[Dict] = Field(None, description="Optional filters")


class ProductResult(BaseModel):
    product_id: str
    name: str
    description: str
    category: str
    brand: str
    price: float
    rating: float
    score: float


class SearchResponse(BaseModel):
    query: str
    user_id: str
    search_results: List[ProductResult]
    recommendations: List[ProductResult]
    query_time_ms: float


@app.on_event("startup")
async def startup_event():
    global config, embedding_generator, semantic_search, cf_model, ranking_model
    global products_df, users_df, product_embeddings, user_embeddings
    
    print("Loading configuration...")
    config = load_config()
    
    base_dir = Path(__file__).parent.parent.parent
    models_dir = base_dir / config['data']['models_dir']
    processed_dir = base_dir / config['data']['processed_dir']
    
    print("Loading data...")
    products_df = pd.read_csv(processed_dir / 'products_processed.csv')
    users_df = pd.read_csv(processed_dir / 'users_processed.csv')
    
    print("Loading embeddings...")
    product_embeddings = np.load(models_dir / 'product_embeddings.npy')
    user_embeddings = np.load(models_dir / 'user_embeddings.npy')
    
    print("Loading embedding model...")
    embedding_generator = EmbeddingGenerator(
        model_name=config['features']['embedding_model']
    )
    
    print("Loading semantic search engine...")
    semantic_search = SemanticSearchEngine(config)
    semantic_search.load(str(models_dir / 'semantic_search'))
    
    print("Loading collaborative filtering model...")
    cf_model = CollaborativeFilteringModel(config)
    try:
        cf_model.load(str(models_dir / 'collaborative_filtering'))
    except Exception as e:
        print(f"Warning: Could not load CF model: {e}")
        cf_model = None
    
    print("Loading ranking model...")
    ranking_model = HybridRankingModel(config)
    try:
        ranking_model.load(str(models_dir / 'ranking'))
    except Exception as e:
        print(f"Warning: Could not load ranking model: {e}")
        ranking_model = None
    
    print("API ready!")


@app.get("/")
async def root():
    return {
        "message": "Hyper-Personalized Product Search & Recommendation API",
        "version": "1.0.0",
        "endpoints": {
            "/search_recommendations": "POST - Search and get personalized recommendations",
            "/health": "GET - Health check",
            "/stats": "GET - System statistics"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "semantic_search": semantic_search is not None,
            "collaborative_filtering": cf_model is not None,
            "ranking": ranking_model is not None
        }
    }


@app.get("/stats")
async def get_stats():
    return {
        "num_products": len(products_df) if products_df is not None else 0,
        "num_users": len(users_df) if users_df is not None else 0,
        "embedding_dim": product_embeddings.shape[1] if product_embeddings is not None else 0
    }


@app.post("/search_recommendations", response_model=SearchResponse)
async def search_recommendations(request: SearchRequest):
    import time
    start_time = time.time()
    
    try:
        query_embedding = embedding_generator.encode([request.query])[0]
        
        initial_k = min(request.top_k * 2, 50)
        product_ids, semantic_scores = semantic_search.search(query_embedding, top_k=initial_k)
        
        candidates = pd.DataFrame({
            'product_id': product_ids,
            'semantic_score': semantic_scores
        })
        candidates = candidates.merge(products_df, on='product_id', how='left')
        
        if request.filters:
            if 'category' in request.filters and request.filters['category']:
                candidates = candidates[candidates['category'] == request.filters['category']]
            if 'price_min' in request.filters:
                candidates = candidates[candidates['price'] >= request.filters['price_min']]
            if 'price_max' in request.filters:
                candidates = candidates[candidates['price'] <= request.filters['price_max']]
        
        if ranking_model and request.user_id in users_df['user_id'].values:
            try:
                ranked = ranking_model.rank(
                    candidates, request.user_id, products_df, users_df,
                    product_embeddings, user_embeddings, cf_model
                )
                candidates = ranked
                score_col = 'ranking_score'
            except Exception as e:
                print(f"Ranking error: {e}")
                score_col = 'semantic_score'
        else:
            score_col = 'semantic_score'
        
        search_results_df = candidates.head(request.top_k)
        
        recommendations_df = pd.DataFrame()
        if cf_model and request.user_id in users_df['user_id'].values:
            try:
                exclude_products = set(search_results_df['product_id'].tolist())
                
                cf_recs = cf_model.recommend_for_user(
                    request.user_id, n=request.top_k, exclude_products=list(exclude_products)
                )
                
                if cf_recs:
                    cf_product_ids = [rec[0] for rec in cf_recs]
                    cf_scores = [rec[1] for rec in cf_recs]
                    
                    recommendations_df = pd.DataFrame({
                        'product_id': cf_product_ids,
                        'score': cf_scores
                    })
                    recommendations_df = recommendations_df.merge(
                        products_df[['product_id', 'name', 'description', 'category', 'brand', 'price', 'rating']],
                        on='product_id', how='left'
                    )
            except Exception as e:
                print(f"CF recommendation error: {e}")
        
        search_results = [
            ProductResult(
                product_id=row['product_id'],
                name=row['name'],
                description=row['description'][:200] if pd.notna(row['description']) else '',
                category=row['category'],
                brand=row['brand'],
                price=float(row['price']),
                rating=float(row['rating']) if pd.notna(row['rating']) else 0.0,
                score=float(row[score_col]) if score_col in row.index else 0.0
            )
            for _, row in search_results_df.iterrows()
        ]
        
        recommendations = [
            ProductResult(
                product_id=row['product_id'],
                name=row['name'],
                description=row['description'][:200] if pd.notna(row['description']) else '',
                category=row['category'],
                brand=row['brand'],
                price=float(row['price']),
                rating=float(row['rating']) if pd.notna(row['rating']) else 0.0,
                score=float(row['score']) if 'score' in row.index else 0.0
            )
            for _, row in recommendations_df.iterrows()
        ] if not recommendations_df.empty else []
        
        query_time = (time.time() - start_time) * 1000
        
        return SearchResponse(
            query=request.query,
            user_id=request.user_id,
            search_results=search_results,
            recommendations=recommendations,
            query_time_ms=query_time
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend/{user_id}")
async def get_recommendations(user_id: str, top_k: int = 10):
    if user_id not in users_df['user_id'].values:
        raise HTTPException(status_code=404, detail="User not found")
    
    try:
        # Try collaborative filtering first
        recommendations = []
        if cf_model is not None:
            recommendations = cf_model.recommend_for_user(user_id, n=top_k)
        
        # Fallback: Use semantic similarity based on user's interaction history
        if not recommendations:
            # Get user's past interactions
            interactions_file = Path(__file__).parent.parent.parent / 'data' / 'raw' / 'interactions.csv'
            if interactions_file.exists():
                interactions_df = pd.read_csv(interactions_file)
                user_interactions = interactions_df[interactions_df['user_id'] == user_id]
                
                if len(user_interactions) > 0:
                    # Get products user has interacted with
                    interacted_products = user_interactions['product_id'].tolist()
                    
                    # Find similar products using semantic search
                    similar_products = {}
                    for product_id in interacted_products[:5]:  # Use last 5 interactions
                        product_info = products_df[products_df['product_id'] == product_id]
                        if len(product_info) > 0:
                            # Use product category and name to find similar items
                            category = product_info.iloc[0]['category']
                            similar = products_df[
                                (products_df['category'] == category) & 
                                (~products_df['product_id'].isin(interacted_products))
                            ].head(5)
                            
                            for _, row in similar.iterrows():
                                if row['product_id'] not in similar_products:
                                    similar_products[row['product_id']] = row
                                    if len(similar_products) >= top_k:
                                        break
                        
                        if len(similar_products) >= top_k:
                            break
                    
                    # Convert to recommendation format
                    recommendations = [(pid, 1.0) for pid in list(similar_products.keys())[:top_k]]
        
        if not recommendations:
            # Last resort: Popular products
            popular_products = products_df.nlargest(top_k, 'rating')['product_id'].tolist()
            recommendations = [(pid, 1.0) for pid in popular_products]
        
        product_ids = [rec[0] for rec in recommendations]
        scores = [rec[1] for rec in recommendations]
        
        recs_df = pd.DataFrame({
            'product_id': product_ids,
            'score': scores
        })
        recs_df = recs_df.merge(products_df, on='product_id', how='left')
        
        results = [
            {
                "product_id": row['product_id'],
                "name": row['name'],
                "category": row.get('category', 'Uncategorized'),
                "description": row.get('description', ''),
                "price": float(row['price']) if pd.notna(row['price']) else 0.0,
                "rating": float(row.get('rating', 0.0)) if pd.notna(row.get('rating')) else 0.0,
                "score": float(row['score'])
            }
            for _, row in recs_df.iterrows()
        ]
        
        return {"user_id": user_id, "recommendations": results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    config = load_config()
    
    uvicorn.run(
        "src.api.app:app",
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api']['reload']
    )
