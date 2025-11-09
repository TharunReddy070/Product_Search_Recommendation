import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from sklearn.metrics import roc_auc_score, precision_score, recall_score, average_precision_score


class RankingMetrics:
    
    @staticmethod
    def precision_at_k(y_true: List, y_pred: List, k: int) -> float:
        if len(y_pred) > k:
            y_pred = y_pred[:k]
        relevant_and_recommended = len(set(y_true) & set(y_pred))
        return relevant_and_recommended / k if k > 0 else 0.0
    
    @staticmethod
    def recall_at_k(y_true: List, y_pred: List, k: int) -> float:
        if len(y_pred) > k:
            y_pred = y_pred[:k]
        relevant_and_recommended = len(set(y_true) & set(y_pred))
        total_relevant = len(y_true)
        return relevant_and_recommended / total_relevant if total_relevant > 0 else 0.0
    
    @staticmethod
    def average_precision(y_true: List, y_pred: List) -> float:
        if not y_true or not y_pred:
            return 0.0
        
        score = 0.0
        num_hits = 0.0
        
        for i, item in enumerate(y_pred):
            if item in y_true:
                num_hits += 1.0
                score += num_hits / (i + 1.0)
        
        return score / len(y_true) if len(y_true) > 0 else 0.0
    
    @staticmethod
    def mean_average_precision(y_trues: List[List], y_preds: List[List]) -> float:
        return np.mean([
            RankingMetrics.average_precision(y_true, y_pred)
            for y_true, y_pred in zip(y_trues, y_preds)
        ])
    
    @staticmethod
    def ndcg_at_k(y_true: List, y_pred: List, k: int, relevance_scores: Dict = None) -> float:
        if len(y_pred) > k:
            y_pred = y_pred[:k]
        
        if relevance_scores is None:
            relevance_scores = {item: 1.0 for item in y_true}
        
        dcg = 0.0
        for i, item in enumerate(y_pred):
            if item in y_true:
                rel = relevance_scores.get(item, 1.0)
                dcg += rel / np.log2(i + 2)
        
        ideal_pred = sorted(y_true, key=lambda x: relevance_scores.get(x, 1.0), reverse=True)[:k]
        idcg = 0.0
        for i, item in enumerate(ideal_pred):
            rel = relevance_scores.get(item, 1.0)
            idcg += rel / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    @staticmethod
    def hit_rate_at_k(y_true: List, y_pred: List, k: int) -> float:
        if len(y_pred) > k:
            y_pred = y_pred[:k]
        return 1.0 if len(set(y_true) & set(y_pred)) > 0 else 0.0
    
    @staticmethod
    def mean_reciprocal_rank(y_trues: List[List], y_preds: List[List]) -> float:
        reciprocal_ranks = []
        
        for y_true, y_pred in zip(y_trues, y_preds):
            for i, item in enumerate(y_pred):
                if item in y_true:
                    reciprocal_ranks.append(1.0 / (i + 1))
                    break
            else:
                reciprocal_ranks.append(0.0)
        
        return np.mean(reciprocal_ranks)


class RecommendationEvaluator:
    
    def __init__(self, k_values: List[int] = [5, 10, 20]):
        self.k_values = k_values
        self.metrics = RankingMetrics()
    
    def evaluate(self, y_trues: List[List], y_preds: List[List]) -> Dict[str, float]:
        results = {}
        
        for k in self.k_values:
            precisions = [self.metrics.precision_at_k(yt, yp, k) for yt, yp in zip(y_trues, y_preds)]
            recalls = [self.metrics.recall_at_k(yt, yp, k) for yt, yp in zip(y_trues, y_preds)]
            ndcgs = [self.metrics.ndcg_at_k(yt, yp, k) for yt, yp in zip(y_trues, y_preds)]
            hit_rates = [self.metrics.hit_rate_at_k(yt, yp, k) for yt, yp in zip(y_trues, y_preds)]
            
            results[f'precision@{k}'] = np.mean(precisions)
            results[f'recall@{k}'] = np.mean(recalls)
            results[f'ndcg@{k}'] = np.mean(ndcgs)
            results[f'hit_rate@{k}'] = np.mean(hit_rates)
        
        results['map'] = self.metrics.mean_average_precision(y_trues, y_preds)
        results['mrr'] = self.metrics.mean_reciprocal_rank(y_trues, y_preds)
        
        return results
    
    def evaluate_from_interactions(self, test_interactions: pd.DataFrame,
                                   recommendations: Dict[str, List[str]]) -> Dict[str, float]:
        ground_truth = test_interactions[
            test_interactions['event_type'].isin(['purchase', 'add_to_cart'])
        ].groupby('user_id')['product_id'].apply(list).to_dict()
        
        y_trues = []
        y_preds = []
        
        for user_id in recommendations.keys():
            if user_id in ground_truth:
                y_trues.append(ground_truth[user_id])
                y_preds.append(recommendations[user_id])
        
        if not y_trues:
            return {}
        
        return self.evaluate(y_trues, y_preds)
    
    def print_results(self, results: Dict[str, float]):
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        for metric, value in results.items():
            print(f"{metric:20s}: {value:.4f}")
        
        print("="*50)


def evaluate_search_quality(search_results: List[pd.DataFrame], ground_truth: List[List[str]],
                           k_values: List[int] = [5, 10, 20]) -> Dict[str, float]:
    evaluator = RecommendationEvaluator(k_values=k_values)
    y_preds = [df['product_id'].tolist() for df in search_results]
    return evaluator.evaluate(ground_truth, y_preds)
