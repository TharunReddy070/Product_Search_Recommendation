import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pickle

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import load_config, setup_logger, get_data_paths
from src.features import (
    EmbeddingGenerator, ProductFeatureEngineer, UserFeatureEngineer, QueryFeatureEngineer
)
from src.models import SemanticSearchEngine, CollaborativeFilteringModel, HybridRankingModel
from src.evaluation import RecommendationEvaluator


def main():
    config = load_config()
    logger = setup_logger(config)
    
    logger.info("="*60)
    logger.info("STARTING TRAINING PIPELINE")
    logger.info("="*60)
    
    paths = get_data_paths(config)
    processed_dir = paths['processed_dir']
    models_dir = paths['models_dir']
    
    logger.info("Loading processed data...")
    products_df = pd.read_csv(processed_dir / 'products_processed.csv')
    users_df = pd.read_csv(processed_dir / 'users_processed.csv')
    interactions_df = pd.read_csv(processed_dir / 'interactions_processed.csv')
    queries_df = pd.read_csv(processed_dir / 'queries_processed.csv')
    
    logger.info(f"Loaded {len(products_df)} products, {len(users_df)} users, {len(interactions_df)} interactions")
    
    logger.info("\n" + "="*60)
    logger.info("STAGE 1: FEATURE ENGINEERING")
    logger.info("="*60)
    
    logger.info("Engineering product features...")
    product_engineer = ProductFeatureEngineer(config)
    
    product_embeddings = product_engineer.create_embeddings(products_df)
    logger.info(f"Created product embeddings: {product_embeddings.shape}")
    
    products_df = product_engineer.create_popularity_features(products_df, interactions_df)
    products_df = product_engineer.create_categorical_features(products_df)
    
    logger.info("Engineering user features...")
    user_engineer = UserFeatureEngineer(config)
    
    users_df = user_engineer.create_rfm_features(users_df, interactions_df)
    users_df = user_engineer.create_preference_features(users_df, interactions_df, products_df)
    
    user_embeddings = user_engineer.create_user_embeddings(
        users_df, interactions_df, product_embeddings, products_df
    )
    logger.info(f"Created user embeddings: {user_embeddings.shape}")
    
    logger.info("Saving features...")
    np.save(models_dir / 'product_embeddings.npy', product_embeddings)
    np.save(models_dir / 'user_embeddings.npy', user_embeddings)
    products_df.to_csv(processed_dir / 'products_with_features.csv', index=False)
    users_df.to_csv(processed_dir / 'users_with_features.csv', index=False)
    
    logger.info("\n" + "="*60)
    logger.info("STAGE 2: SEMANTIC SEARCH")
    logger.info("="*60)
    
    semantic_search = SemanticSearchEngine(config)
    semantic_search.build_index(product_embeddings, products_df['product_id'].values)
    semantic_search.save(str(models_dir / 'semantic_search'))
    logger.info("Semantic search engine trained and saved")
    
    query_engineer = QueryFeatureEngineer(config)
    test_query = "comfortable shoes"
    query_emb = query_engineer.create_embeddings([test_query])[0]
    test_results, test_scores = semantic_search.search(query_emb, top_k=5)
    logger.info(f"Test query: '{test_query}'")
    logger.info(f"Top result: {test_results[0]} (score: {test_scores[0]:.4f})")
    
    logger.info("\n" + "="*60)
    logger.info("STAGE 3: COLLABORATIVE FILTERING")
    logger.info("="*60)
    
    cf_model = CollaborativeFilteringModel(config)
    cf_model.train(interactions_df)
    cf_model.save(str(models_dir / 'collaborative_filtering'))
    logger.info("Collaborative filtering model trained and saved")
    
    test_user = users_df['user_id'].iloc[0]
    test_recs = cf_model.recommend_for_user(test_user, n=5)
    logger.info(f"Test recommendations for user {test_user}:")
    for pid, score in test_recs[:3]:
        logger.info(f"  - {pid}: {score:.4f}")
    
    logger.info("\n" + "="*60)
    logger.info("STAGE 4: HYBRID RANKING MODEL")
    logger.info("="*60)
    
    ranking_model = HybridRankingModel(config)
    
    logger.info("Creating training data...")
    training_data = ranking_model.create_training_data(
        products_df, users_df, interactions_df,
        product_embeddings, user_embeddings, cf_model
    )
    
    logger.info("Training ranking model...")
    ranking_model.train(training_data)
    ranking_model.save(str(models_dir / 'ranking'))
    logger.info("Ranking model trained and saved")
    
    logger.info("\n" + "="*60)
    logger.info("STAGE 5: EVALUATION")
    logger.info("="*60)
    
    from sklearn.model_selection import train_test_split
    
    train_interactions, test_interactions = train_test_split(
        interactions_df, test_size=0.2, random_state=42
    )
    
    evaluator = RecommendationEvaluator(k_values=[5, 10, 20])
    
    test_users = test_interactions['user_id'].unique()[:100]
    
    recommendations = {}
    ground_truth_dict = {}
    
    logger.info(f"Evaluating on {len(test_users)} test users...")
    
    for user_id in test_users:
        user_test_products = test_interactions[
            (test_interactions['user_id'] == user_id) &
            (test_interactions['event_type'].isin(['purchase', 'add_to_cart']))
        ]['product_id'].tolist()
        
        if user_test_products:
            try:
                user_recs = cf_model.recommend_for_user(user_id, n=20)
                rec_products = [pid for pid, _ in user_recs]
                
                recommendations[user_id] = rec_products
                ground_truth_dict[user_id] = user_test_products
            except:
                pass
    
    results = evaluator.evaluate_from_interactions(test_interactions, recommendations)
    evaluator.print_results(results)
    
    with open(models_dir / 'evaluation_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*60)
    logger.info(f"Models saved to: {models_dir}")
    logger.info("\nNext steps:")
    logger.info("  1. Start API: python src/api/app.py")
    logger.info("  2. Launch UI: streamlit run ui/app.py")


if __name__ == "__main__":
    main()
