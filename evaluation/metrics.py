"""
Evaluation module - Metrics for recommendations and generation
"""
import numpy as np
from typing import List, Dict, Any, Tuple
from utils.logger import setup_logger


class EvaluationMetrics:
    """
    Calculate evaluation metrics for recommendations and content
    """
    
    def __init__(self):
        self.eval_logger = setup_logger("Evaluation")
    
    # ============= Recommendation Metrics =============
    
    def ndcg_k(
        self,
        relevances: List[float],
        k: int = 10
    ) -> float:
        """
        Normalized Discounted Cumulative Gain
        
        Args:
            relevances: List of relevance scores (0-1)
            k: Number of top items
            
        Returns:
            NDCG@K score
        """
        self.eval_logger.info(f"Calculating NDCG@{k}")
        
        # DCG
        gains = relevances[:k]
        discounts = np.log2(np.arange(2, len(gains) + 2))
        dcg = np.sum(gains / discounts)
        
        # IDCG (ideal ranking)
        ideal_gains = sorted(relevances, reverse=True)[:k]
        ideal_discounts = np.log2(np.arange(2, len(ideal_gains) + 2))
        idcg = np.sum(ideal_gains / ideal_discounts)
        
        # NDCG
        ndcg = dcg / idcg if idcg > 0 else 0
        return float(np.clip(ndcg, 0, 1))
    
    def mrr_k(
        self,
        ranked_items: List[Dict[str, Any]],
        target_item_id: str,
        k: int = 10
    ) -> float:
        """
        Mean Reciprocal Rank
        
        Args:
            ranked_items: Ranked list of items
            target_item_id: ID of target item
            k: Rank cutoff
            
        Returns:
            MRR score
        """
        self.eval_logger.info(f"Calculating MRR@{k}")
        
        for i, item in enumerate(ranked_items[:k]):
            if item.get('id') == target_item_id:
                return 1.0 / (i + 1)
        
        return 0.0
    
    def recall_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int = 10
    ) -> float:
        """
        Recall@K - Fraction of relevant items in top-K
        
        Args:
            recommendations: Recommended item IDs
            relevant_items: Relevant item IDs
            k: Rank cutoff
            
        Returns:
            Recall@K score
        """
        self.eval_logger.info(f"Calculating Recall@{k}")
        
        if len(relevant_items) == 0:
            return 0.0
        
        relevant_set = set(relevant_items)
        rec_at_k = set(recommendations[:k])
        
        recall = len(rec_at_k & relevant_set) / len(relevant_set)
        return float(recall)
    
    def precision_k(
        self,
        recommendations: List[str],
        relevant_items: List[str],
        k: int = 10
    ) -> float:
        """
        Precision@K - Fraction of top-K that are relevant
        
        Args:
            recommendations: Recommended item IDs
            relevant_items: Relevant item IDs
            k: Rank cutoff
            
        Returns:
            Precision@K score
        """
        self.eval_logger.info(f"Calculating Precision@{k}")
        
        if len(recommendations) == 0:
            return 0.0
        
        relevant_set = set(relevant_items)
        rec_at_k = set(recommendations[:k])
        
        precision = len(rec_at_k & relevant_set) / len(rec_at_k)
        return float(precision)
    
    def coverage(
        self,
        all_recommendations: List[List[str]],
        catalog_size: int
    ) -> float:
        """
        Catalog Coverage - Fraction of catalog recommended
        
        Args:
            all_recommendations: All user recommendations
            catalog_size: Total catalog size
            
        Returns:
            Coverage score (0-1)
        """
        self.eval_logger.info("Calculating Coverage")
        
        recommended_items = set()
        for recs in all_recommendations:
            recommended_items.update(recs)
        
        coverage = len(recommended_items) / catalog_size
        return float(np.clip(coverage, 0, 1))
    
    def diversity(
        self,
        recommendations: List[Dict[str, Any]],
        similarity_fn=None
    ) -> float:
        """
        Diversity - Average dissimilarity between recommended items
        
        Args:
            recommendations: Recommended items
            similarity_fn: Function to compute similarity
            
        Returns:
            Diversity score (0-1, higher is more diverse)
        """
        self.eval_logger.info("Calculating Diversity")
        
        if len(recommendations) < 2:
            return 1.0
        
        # Default: use tag-based similarity
        if similarity_fn is None:
            similarity_fn = self._tag_similarity
        
        dissimilarities = []
        for i in range(len(recommendations)):
            for j in range(i + 1, len(recommendations)):
                sim = similarity_fn(recommendations[i], recommendations[j])
                dissimilarities.append(1 - sim)
        
        diversity = np.mean(dissimilarities) if dissimilarities else 0
        return float(np.clip(diversity, 0, 1))
    
    # ============= Content Generation Metrics =============
    
    def rouge_score(
        self,
        generated: str,
        reference: str
    ) -> Dict[str, float]:
        """
        ROUGE Score for content quality (simplified)
        
        Args:
            generated: Generated text
            reference: Reference text
            
        Returns:
            ROUGE scores (precision, recall, f1)
        """
        self.eval_logger.info("Calculating ROUGE score")
        
        gen_tokens = set(generated.lower().split())
        ref_tokens = set(reference.lower().split())
        
        overlap = len(gen_tokens & ref_tokens)
        
        precision = overlap / len(gen_tokens) if gen_tokens else 0
        recall = overlap / len(ref_tokens) if ref_tokens else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1)
        }
    
    def readability_score(
        self,
        text: str
    ) -> Dict[str, float]:
        """
        Readability assessment
        
        Args:
            text: Text to assess
            
        Returns:
            Readability metrics
        """
        self.eval_logger.info("Calculating Readability")
        
        words = text.split()
        sentences = text.split('.')
        
        avg_word_length = np.mean([len(w) for w in words]) if words else 0
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        
        # Flesch Reading Ease (simplified)
        readability_score = 206.835 - 1.015 * avg_sentence_length - 84.6 * (avg_word_length / len(words)) if len(words) > 0 else 0
        
        return {
            'avg_word_length': float(avg_word_length),
            'avg_sentence_length': float(avg_sentence_length),
            'readability_score': float(np.clip(readability_score, 0, 100))
        }
    
    def coherence_score(
        self,
        text: str
    ) -> float:
        """
        Coherence score for generated text (simplified)
        
        Args:
            text: Text to assess
            
        Returns:
            Coherence score (0-1)
        """
        self.eval_logger.info("Calculating Coherence")
        
        # Simple heuristic: check for topic consistency
        # In real implementation, use semantic similarity
        
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        if len(sentences) < 2:
            return 1.0
        
        # Score based on structural coherence
        coherence = 0.7 + 0.1 * min(len(sentences) / 5, 1)
        
        return float(np.clip(coherence, 0, 1))
    
    # ============= Explainability Metrics =============
    
    def faithfulness(
        self,
        explanation: Dict[str, Any],
        actual_scores: Dict[str, float]
    ) -> float:
        """
        Faithfulness - Does explanation match actual model behavior?
        
        Args:
            explanation: Explanation data
            actual_scores: Actual model scores
            
        Returns:
            Faithfulness score (0-1)
        """
        self.eval_logger.info("Calculating Faithfulness")
        
        # Compare explained importance with actual importance
        explained_importance = explanation.get('feature_importance', {})
        
        if not explained_importance or not actual_scores:
            return 0.5
        
        # Calculate correlation between explained and actual
        scores = []
        for feature in explained_importance:
            if feature in actual_scores:
                scores.append(abs(explained_importance[feature] - actual_scores[feature]))
        
        faithfulness = 1 - np.mean(scores) if scores else 0.5
        return float(np.clip(faithfulness, 0, 1))
    
    def plausibility(
        self,
        explanation: str
    ) -> float:
        """
        Plausibility - Does explanation make intuitive sense?
        
        Args:
            explanation: Natural language explanation
            
        Returns:
            Plausibility score (0-1)
        """
        self.eval_logger.info("Calculating Plausibility")
        
        # Heuristic: longer, more structured explanations are more plausible
        word_count = len(explanation.split())
        structure_score = 1.0 if '.' in explanation and len(explanation.split()) > 10 else 0.5
        
        plausibility = min(0.5 + 0.3 * (word_count / 100), 1.0) * structure_score
        
        return float(np.clip(plausibility, 0, 1))
    
    def trust_score(
        self,
        recommendation_score: float,
        explanation_quality: float,
        user_feedback_positive: bool
    ) -> float:
        """
        Calculate overall trust score
        
        Args:
            recommendation_score: Recommendation confidence
            explanation_quality: Quality of explanation
            user_feedback_positive: Whether user found recommendation helpful
            
        Returns:
            Trust score (0-1)
        """
        self.eval_logger.info("Calculating Trust Score")
        
        feedback_score = 1.0 if user_feedback_positive else 0.5
        
        trust = (
            0.4 * recommendation_score +
            0.4 * explanation_quality +
            0.2 * feedback_score
        )
        
        return float(np.clip(trust, 0, 1))
    
    # ============= Helper Methods =============
    
    def _tag_similarity(
        self,
        item1: Dict[str, Any],
        item2: Dict[str, Any]
    ) -> float:
        """Calculate tag-based similarity"""
        tags1 = set(item1.get('tags', []))
        tags2 = set(item2.get('tags', []))
        
        if not tags1 and not tags2:
            return 0
        
        intersection = len(tags1 & tags2)
        union = len(tags1 | tags2)
        
        return intersection / union if union > 0 else 0
    
    def generate_report(
        self,
        metrics_dict: Dict[str, float]
    ) -> str:
        """Generate evaluation report"""
        self.eval_logger.info("Generating evaluation report")
        
        report = "=== Evaluation Report ===\n"
        for metric_name, value in metrics_dict.items():
            report += f"{metric_name}: {value:.3f}\n"
        
        return report
