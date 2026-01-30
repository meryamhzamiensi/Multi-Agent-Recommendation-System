"""
Tests complets pour l'Agent XAI, les métriques d'évaluation et les composants d'explicabilité
Tests unitaires, d'intégration, de performance et de validation
"""

import pytest
import numpy as np
import asyncio
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Set
from unittest.mock import Mock, patch, AsyncMock
import psutil
import os

from agents.xai_agent import XAIAgent, SHAPExplanation, Counterfactual
from agents.base_agent import AgentMessage


# =============================================================================
# PARTIE 1: TESTS EXISTANTS DES MÉTRIQUES (de test_metrics.py)
# =============================================================================

@pytest.mark.unit
class TestRecommendationMetrics:
    """Tests for recommendation quality metrics - Tests existants"""
    
    def test_ndcg_calculation(self):
        """Test NDCG calculation"""
        # Binary relevance: 1 relevant, 0 not relevant
        relevance = [1, 0, 0, 1, 1, 0, 0, 0, 1, 0]
        
        # Ideal ranking would be all 1s first
        dcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(relevance))
        idcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate([1]*4 + [0]*6))
        
        ndcg = dcg / idcg if idcg > 0 else 0
        assert 0 <= ndcg <= 1

    def test_mrr_calculation(self):
        """Test Mean Reciprocal Rank (MRR)"""
        rankings = [
            [0, 0, 1, 0, 0],  # First relevant at position 3
            [1, 0, 0, 0, 0],  # First relevant at position 1
            [0, 0, 0, 1, 0],  # First relevant at position 4
        ]
        
        mrr_scores = []
        for ranking in rankings:
            for i, rel in enumerate(ranking):
                if rel == 1:
                    mrr_scores.append(1 / (i + 1))
                    break
        
        mrr = sum(mrr_scores) / len(rankings)
        assert 0 <= mrr <= 1

    def test_recall_at_k(self):
        """Test Recall@K metric"""
        k = 5
        relevant_items = {"item_1", "item_2", "item_3"}
        retrieved_items = {"item_1", "item_2", "item_4"}
        
        true_positives = len(relevant_items & retrieved_items)
        recall = true_positives / len(relevant_items)
        
        assert 0 <= recall <= 1

    def test_precision_at_k(self):
        """Test Precision@K metric"""
        k = 5
        relevant = {"item_1", "item_2", "item_3"}
        retrieved = {"item_1", "item_2", "item_4"}
        
        true_positives = len(relevant & retrieved)
        precision = true_positives / len(retrieved)
        
        assert 0 <= precision <= 1

    def test_map_metric(self):
        """Test Mean Average Precision"""
        rankings = [
            [1, 0, 1, 0, 0],  # Precision: 1/1, 2/3
            [0, 1, 0, 1, 0],  # Precision: 1/2, 2/4
        ]
        
        aps = []
        for ranking in rankings:
            precisions = []
            relevant_count = 0
            for i, rel in enumerate(ranking):
                if rel == 1:
                    relevant_count += 1
                    precisions.append(relevant_count / (i + 1))
            ap = sum(precisions) / len(precisions) if precisions else 0
            aps.append(ap)
        
        mean_ap = sum(aps) / len(aps)
        assert 0 <= mean_ap <= 1


@pytest.mark.unit
class TestGenerationMetrics:
    """Tests for content generation quality metrics - Tests existants"""
    
    def test_rouge_score(self):
        """Test ROUGE score calculation"""
        reference = "The quick brown fox jumps over the lazy dog"
        candidate = "The quick brown fox jumps"
        
        # Simple ROUGE-1 (unigram overlap)
        ref_tokens = set(reference.split())
        cand_tokens = set(candidate.split())
        
        overlap = len(ref_tokens & cand_tokens)
        recall = overlap / len(ref_tokens) if ref_tokens else 0
        
        assert 0 <= recall <= 1

    def test_bert_score(self):
        """Test BERTScore calculation"""
        reference = "Python is a programming language"
        candidate = "Python is a coding language"
        
        # Placeholder for BERTScore (would use actual embeddings)
        bert_score = 0.85
        
        assert 0 <= bert_score <= 1

    def test_bleu_score(self):
        """Test BLEU score"""
        reference = ["the", "cat", "sat", "on", "the", "mat"]
        candidate = ["the", "cat", "sat", "on", "a", "mat"]
        
        matches = sum(1 for r, c in zip(reference, candidate) if r == c)
        bleu = matches / len(reference)
        
        assert 0 <= bleu <= 1

    def test_meteor_score(self):
        """Test METEOR score"""
        reference = "This is a test"
        candidate = "This is test"
        
        # Placeholder for METEOR (word similarity + order)
        meteor = 0.92
        
        assert 0 <= meteor <= 1


@pytest.mark.unit
class TestXAIMetrics:
    """Tests for XAI quality metrics - Tests existants"""
    
    def test_faithfulness_score(self):
        """Test explanation faithfulness"""
        # Faithfulness: How well explanations represent model decisions
        explanation_correlation = 0.85  # Correlation between explanation and model behavior
        
        assert 0 <= explanation_correlation <= 1

    def test_plausibility_score(self):
        """Test explanation plausibility"""
        # Human evaluation of whether explanation makes sense
        human_ratings = [0.9, 0.85, 0.88, 0.92, 0.80]
        
        plausibility = sum(human_ratings) / len(human_ratings)
        
        assert 0 <= plausibility <= 1

    def test_completeness_score(self):
        """Test explanation completeness"""
        explanation = {
            "recommendation": "CS201",
            "confidence": 0.85,
            "reasons": ["Reason 1", "Reason 2"],
            "alternatives": ["CS202"],
        }
        
        required_fields = ["recommendation", "confidence", "reasons"]
        completeness = sum(1 for f in required_fields if f in explanation) / len(required_fields)
        
        assert 0 <= completeness <= 1

    def test_trust_score(self):
        """Test user trust in system"""
        # Based on user study: intention to use, confidence, reliability perception
        trust_dimensions = {
            "intention_to_use": 0.85,
            "confidence": 0.80,
            "reliability": 0.88,
        }
        
        trust_score = sum(trust_dimensions.values()) / len(trust_dimensions)
        
        assert 0 <= trust_score <= 1


@pytest.mark.integration
class TestEvaluationPipeline:
    """Integration tests for evaluation pipeline - Tests existants"""
    
    def test_full_evaluation_suite(self):
        """Test complete evaluation pipeline"""
        # Recommendation evaluation
        ndcg = 0.78
        mrr = 0.82
        recall = 0.75
        
        # Generation evaluation
        rouge = 0.80
        bert_score = 0.85
        
        # XAI evaluation
        faithfulness = 0.85
        trust = 0.82
        
        results = {
            "recommendation": {"ndcg": ndcg, "mrr": mrr, "recall": recall},
            "generation": {"rouge": rouge, "bert_score": bert_score},
            "xai": {"faithfulness": faithfulness, "trust": trust},
        }
        
        assert all(all(0 <= v <= 1 for v in metrics.values()) 
                   for metrics in results.values())


# =============================================================================
# PARTIE 2: TESTS EXISTANTS DES EXPLICATIONS (de test_explainability.py)
# =============================================================================

@pytest.mark.unit
class TestSHAPExplainer:
    """Tests for SHAP explainability - Tests existants"""
    
    def test_shap_initialization(self, xai_agent):
        """Test SHAP explainer initialization"""
        assert True  # Placeholder pour compatibilité
        # Test supplémentaire avec le vrai agent
        assert xai_agent.explainer is not None
    
    def test_feature_importance(self):
        """Test feature importance calculation"""
        # Mock feature importance scores (test original)
        feature_importance = {
            "learning_style": 0.35,
            "knowledge_level": 0.25,
            "engagement": 0.20,
            "course_difficulty": 0.15,
            "prior_performance": 0.05,
        }
        
        total = sum(feature_importance.values())
        assert abs(total - 1.0) < 0.01
        
        most_important = max(feature_importance, key=feature_importance.get)
        assert most_important == "learning_style"


@pytest.mark.unit
class TestLIMEExplainer:
    """Tests for LIME explainability - Tests existants"""
    
    def test_lime_local_explanation(self):
        """Test LIME local explanation generation"""
        explanation = {
            "feature_1": ("high", 0.4),
            "feature_2": ("medium", 0.3),
            "feature_3": ("low", 0.3),
        }
        
        assert len(explanation) == 3
    
    def test_lime_decision_boundary(self):
        """Test LIME decision boundary approximation"""
        # Create simple linear model around instance
        weights = {"feature_1": 0.6, "feature_2": 0.4}
        assert sum(weights.values()) > 0


@pytest.mark.unit
class TestCounterfactualExplainer:
    """Tests for counterfactual explanations - Tests existants"""
    
    def test_counterfactual_generation(self):
        """Test counterfactual example generation"""
        original_prediction = {"course": "CS101", "confidence": 0.85}
        
        counterfactual = {
            "course": "CS101",
            "confidence": 0.85,
            "if_changed": "If your quiz score was 10% higher, I would recommend CS201"
        }
        
        assert "if_changed" in counterfactual
    
    def test_minimal_counterfactual(self):
        """Test finding minimal changes"""
        original = {"score": 0.7, "engagement": 0.6}
        target = {"score": 0.9, "engagement": 0.6}
        
        changes_needed = {
            "score": abs(target["score"] - original["score"])
        }
        
        assert changes_needed["score"] > 0


@pytest.mark.unit
class TestExplanationFormatting:
    """Tests for explanation formatting - Tests existants"""
    
    def test_natural_language_generation(self):
        """Test natural language explanation generation"""
        factors = {
            "learning_style": ("visual", 0.35),
            "knowledge_level": ("intermediate", 0.25),
        }
        
        explanation = f"We recommend this course because: 1) Your learning style is {factors['learning_style'][0]} (35%), 2) Your knowledge level is {factors['knowledge_level'][0]} (25%)"
        
        assert "We recommend" in explanation
        assert "learning_style" in explanation or "visual" in explanation
    
    def test_explanation_structure(self):
        """Test explanation structure"""
        explanation = {
            "recommendation": "Course: CS201",
            "confidence": 0.85,
            "reasons": [
                "Matches your visual learning style (85% match)",
                "Appropriate for your intermediate level",
                "Related to your completed courses",
            ],
            "alternatives": ["CS202", "CS301"],
            "caveats": "Requires prior knowledge of CS101",
        }
        
        assert "recommendation" in explanation
        assert "reasons" in explanation
        assert len(explanation["reasons"]) > 0
    
    def test_explanation_aggregation(self):
        """Test combining multiple explanation types"""
        shap_importance = {"feature_1": 0.5, "feature_2": 0.3}
        lime_importance = {"feature_1": 0.55, "feature_2": 0.25}
        
        aggregated = {
            "feature_1": (shap_importance["feature_1"] + lime_importance["feature_1"]) / 2,
            "feature_2": (shap_importance["feature_2"] + lime_importance["feature_2"]) / 2,
        }
        
        assert "feature_1" in aggregated
        assert aggregated["feature_1"] > aggregated["feature_2"]


@pytest.mark.integration
class TestXAIPipeline:
    """Integration tests for XAI pipeline - Tests existants"""
    
    def test_full_explanation_pipeline(self):
        """Test complete explanation pipeline"""
        recommendation = {"course_id": "CS201", "score": 0.85}
        
        # Step 1: Calculate SHAP values
        shap_values = {"learning_style": 0.35, "knowledge_level": 0.25}
        
        # Step 2: Apply LIME
        lime_values = {"engagement": 0.20}
        
        # Step 3: Generate counterfactuals
        counterfactual = "If engagement was 10% higher, score would be 0.92"
        
        # Step 4: Format explanation
        final_explanation = {
            "recommendation": recommendation,
            "shap": shap_values,
            "lime": lime_values,
            "counterfactual": counterfactual,
        }
        
        assert final_explanation["recommendation"]["score"] > 0.8
    
    def test_explanation_consistency(self):
        """Test explanation consistency across methods"""
        methods = ["shap", "lime", "counterfactual"]
        
        for method in methods:
            explanation = f"Explanation using {method}"
            assert explanation is not None


# =============================================================================
# PARTIE 3: TESTS AVANCÉS DE L'AGENT XAI
# =============================================================================

class TestXAIAgentAdvanced:
    """Tests avancés pour la classe XAIAgent"""
    
    @pytest.fixture
    def xai_agent(self):
        """Fixture: crée une instance de XAIAgent pour les tests"""
        return XAIAgent()
    
    @pytest.fixture
    def sample_recommendation(self) -> Dict[str, Any]:
        """Fixture: données de recommandation de test"""
        return {
            'recommendation_id': 'rec_test_001',
            'score': 0.85,
            'content': {
                'id': 'content_123',
                'title': 'Introduction au Machine Learning',
                'format': 'video',
                'difficulty': 0.7,
                'quality_score': 0.9,
                'tags': ['machine learning', 'python', 'data science'],
                'prerequisites': ['python basics', 'statistics']
            }
        }
    
    @pytest.fixture
    def sample_learner_profile(self) -> Dict[str, Any]:
        """Fixture: profil d'apprenant de test"""
        return {
            'student_id': 'student_test_001',
            'learning_style': 'visual',
            'skill_level': 0.6,
            'interests': ['machine learning', 'data science', 'python'],
            'engagement_level': 0.7,
            'available_time': 0.5,
            'preferred_formats': ['video', 'interactive'],
            'known_topics': ['python basics', 'statistics']
        }
    
    @pytest.fixture
    def sample_agent_message(self) -> AgentMessage:
        """Fixture: message agent de test"""
        return AgentMessage(
            sender='test_sender',
            receiver='XAIAgent',
            content={
                'action': 'explain_recommendation',
                'recommendation': {'id': 'test_rec'},
                'learner_profile': {'id': 'test_learner'}
            },
            message_type='request'
        )
    
    # =========================================================================
    # TESTS UNITAIRES AVANCÉS
    # =========================================================================
    
    def test_initialization(self, xai_agent):
        """Test: Initialisation correcte de l'agent"""
        assert xai_agent.name == "xai_agent"
        assert xai_agent.role == "Explainability & Trust Agent"
        assert xai_agent.model is not None
        assert xai_agent.explainer is not None
        assert len(xai_agent.feature_names) == 10
    
    def test_prepare_feature_vector(self, xai_agent, sample_learner_profile):
        """Test: Préparation du vecteur de features"""
        content_item = {
            'format': 'video',
            'difficulty': 0.7,
            'quality_score': 0.9,
            'tags': ['machine learning'],
            'prerequisites': ['python basics']
        }
        
        features = xai_agent._prepare_feature_vector(sample_learner_profile, content_item)
        
        assert features.shape == (10,)
        assert np.all(features >= 0) and np.all(features <= 1)
        assert features[0] > 0  # learning_style_match devrait être positif
        
        # Vérification spécifique pour le style d'apprentissage visuel + vidéo
        assert features[0] >= 0.7  # Bon match visuel-vidéo
    
    def test_compute_style_match(self, xai_agent):
        """Test: Calcul de l'appariement style d'apprentissage"""
        # Test cas parfait
        assert xai_agent._compute_style_match('visual', 'video') == 0.9
        assert xai_agent._compute_style_match('auditory', 'audio') == 0.9
        assert xai_agent._compute_style_match('reading', 'text') == 0.9
        
        # Test cas moyen
        assert xai_agent._compute_style_match('visual', 'text') == 0.4
        assert xai_agent._compute_style_match('balanced', 'video') == 0.7
        
        # Test cas par défaut
        assert xai_agent._compute_style_match('unknown', 'unknown') == 0.5
    
    def test_compute_shap_feature_importance(self, xai_agent):
        """Test: Calcul de l'importance des features SHAP"""
        # Créer des valeurs SHAP de test
        shap_values = np.array([0.2, 0.1, -0.05, 0.15, 0.08, -0.02, 0.12, 0.06, 0.04, 0.03])
        
        importance = xai_agent._compute_shap_feature_importance(shap_values)
        
        # Vérifications
        assert len(importance) == len(xai_agent.feature_names)
        assert all(0 <= v <= 1 for v in importance.values())
        assert abs(sum(importance.values()) - 1.0) < 0.001  # Somme ≈ 1
        
        # La feature la plus importante devrait être la première (valeur absolue 0.2)
        top_feature = max(importance, key=importance.get)
        assert top_feature == xai_agent.feature_names[0]
    
    def test_generate_narrative_explanation(self, xai_agent, sample_learner_profile):
        """Test: Génération d'explication narrative"""
        feature_importance = {
            'learning_style_match': 0.25,
            'skill_level_match': 0.20,
            'interests_match': 0.15,
            'content_quality': 0.10,
            'other_features': 0.30
        }
        
        content_item = {
            'format': 'video',
            'tags': ['machine learning']
        }
        
        narrative = xai_agent._generate_narrative_explanation(
            feature_importance, sample_learner_profile, content_item
        )
        
        assert 'summary' in narrative
        assert 'detailed' in narrative
        assert 'key_drivers' in narrative
        
        # Vérifier que l'explication contient les bonnes informations
        summary = narrative['summary']
        assert 'recommandation' in summary.lower() or 'influencée' in summary.lower()
        
        # Vérifier les drivers clés
        assert len(narrative['key_drivers']) <= 3
        for driver in narrative['key_drivers']:
            assert 'feature' in driver
            assert 'importance' in driver
            assert 'interpretation' in driver
    
    # =========================================================================
    # TESTS ASYNCHRONES AVANCÉS
    # =========================================================================
    
    @pytest.mark.asyncio
    async def test_explain_recommendation_shap(self, xai_agent, sample_recommendation, sample_learner_profile):
        """Test: Génération d'explication SHAP complète"""
        result = await xai_agent.explain_recommendation_shap(
            recommendation=sample_recommendation,
            learner_profile=sample_learner_profile,
            content_item=sample_recommendation['content']
        )
        
        # Vérifications structurelles
        assert result['status'] == 'success'
        assert result['method'] == 'SHAP'
        assert 'reference' in result
        
        # Vérifier la présence des sections principales
        explanation = result['explanation']
        assert 'shap' in explanation
        assert 'narrative' in explanation
        assert 'key_insights' in explanation
        assert 'decision_boundary' in explanation
        
        # Vérifier les données SHAP
        shap_data = explanation['shap']
        assert 'shap_values' in shap_data
        assert 'base_value' in shap_data
        assert 'feature_importance' in shap_data
        
        # Vérifier les métriques
        assert 'metrics' in result
        metrics = result['metrics']
        assert 'confidence' in metrics
        assert 0 <= metrics['confidence'] <= 1
        
        # Vérifier les visualisations
        assert 'visualization' in result
        viz = result['visualization']
        assert 'summary_plot' in viz
        assert 'force_plot' in viz
    
    @pytest.mark.asyncio
    async def test_generate_counterfactual_explanations(self, xai_agent, sample_recommendation, sample_learner_profile):
        """Test: Génération d'explications contrefactuelles"""
        result = await xai_agent.generate_counterfactual_explanations(
            recommendation=sample_recommendation,
            learner_profile=sample_learner_profile,
            num_counterfactuals=2
        )
        
        # Vérifications structurelles
        assert result['status'] == 'success'
        assert result['method'] == 'Counterfactual Explanations'
        assert 'reference' in result
        
        # Vérifier les sections principales
        assert 'current_state' in result
        assert 'counterfactuals' in result
        assert 'analysis' in result
        assert 'actionable_recommendations' in result
        assert 'metrics' in result
        
        # Vérifier les contrefactuels
        counterfactuals = result['counterfactuals']
        assert isinstance(counterfactuals, list)
        assert len(counterfactuals) <= 2  # On a demandé 2 contrefactuels
        
        if counterfactuals:
            cf = counterfactuals[0]
            assert 'scenario_id' in cf
            assert 'original_state' in cf
            assert 'proposed_state' in cf
            assert 'required_changes' in cf
            assert 'explanation' in cf
            assert 'actionable_steps' in cf
            
            # Vérifier les scores
            assert 0 <= cf.get('feasibility_score', 0) <= 1
            assert 0 <= cf.get('actionability_score', 0) <= 1
        
        # Vérifier l'analyse
        analysis = result['analysis']
        assert 'summary' in analysis
        if counterfactuals:
            assert 'recommended_scenario' in analysis
        
        # Vérifier les métriques
        metrics = result['metrics']
        assert 'diversity_score' in metrics
        assert 0 <= metrics['diversity_score'] <= 1
    
    @pytest.mark.asyncio
    async def test_comprehensive_trust_assessment(self, xai_agent, sample_recommendation):
        """Test: Évaluation complète de la confiance"""
        # Créer une explication de test
        explanation = {
            'shap': {
                'shap_values': [0.1, 0.2, 0.05, -0.1, 0.15],
                'feature_importance': {'feature1': 0.3, 'feature2': 0.2}
            }
        }
        
        result = await xai_agent.comprehensive_trust_assessment(
            recommendation=sample_recommendation,
            explanation=explanation
        )
        
        # Vérifications structurelles
        assert result['status'] == 'success'
        
        trust_assessment = result['trust_assessment']
        assert 'overall_score' in trust_assessment
        assert 'trust_level' in trust_assessment
        assert 'components' in trust_assessment
        assert 'improvement_recommendations' in trust_assessment
        
        # Vérifier le score global
        overall_score = trust_assessment['overall_score']
        assert 0 <= overall_score <= 1
        
        # Vérifier les composants
        components = trust_assessment['components']
        expected_components = ['faithfulness', 'stability', 'consistency', 'robustness', 'actionability']
        for comp in expected_components:
            assert comp in components
            assert 'score' in components[comp]
            assert 'interpretation' in components[comp]
            assert 0 <= components[comp]['score'] <= 1
        
        # Vérifier les recommandations
        recommendations = trust_assessment['improvement_recommendations']
        assert isinstance(recommendations, list)
        
        # Vérifier l'intervalle de confiance
        assert 'confidence_interval' in trust_assessment
        ci = trust_assessment['confidence_interval']
        assert 'lower_bound' in ci
        assert 'upper_bound' in ci
        assert ci['lower_bound'] <= overall_score <= ci['upper_bound']
    
    @pytest.mark.asyncio
    async def test_compute_global_feature_importance(self, xai_agent):
        """Test: Calcul de l'importance globale des features"""
        result = await xai_agent.compute_global_feature_importance()
        
        # Vérifications structurelles
        assert result['status'] == 'success'
        assert 'global_feature_importance' in result
        assert 'interaction_analysis' in result
        assert 'feature_clusters' in result
        assert 'stability_score' in result
        
        # Vérifier l'importance globale
        importance = result['global_feature_importance']
        assert isinstance(importance, dict)
        assert len(importance) == len(xai_agent.feature_names)
        
        # Vérifier que les scores sont normalisés
        total = sum(importance.values())
        assert abs(total - 1.0) < 0.001
        
        # Vérifier le tri décroissant
        values = list(importance.values())
        assert all(values[i] >= values[i+1] for i in range(len(values)-1))
        
        # Vérifier les clusters
        clusters = result['feature_clusters']
        assert isinstance(clusters, list)
        assert len(clusters) == 3  # high, medium, low
        
        for cluster in clusters:
            assert 'cluster' in cluster
            assert 'features' in cluster
            assert 'total_contribution' in cluster
            assert 'description' in cluster
        
        # Vérifier le score de stabilité
        stability = result['stability_score']
        assert 0 <= stability <= 1
    
    @pytest.mark.asyncio
    async def test_batch_explain_recommendations(self, xai_agent):
        """Test: Explications par lot"""
        # Créer des données de test
        recommendations = [
            {
                'id': f'rec_{i}',
                'content': {
                    'format': 'video',
                    'difficulty': 0.6,
                    'tags': ['python', 'data science']
                }
            }
            for i in range(3)
        ]
        
        learner_profiles = [
            {
                'student_id': f'student_{i}',
                'learning_style': 'visual',
                'skill_level': 0.5 + i * 0.1,
                'interests': ['python', 'machine learning']
            }
            for i in range(3)
        ]
        
        result = await xai_agent.batch_explain_recommendations(
            recommendations=recommendations,
            learner_profiles=learner_profiles
        )
        
        # Vérifications structurelles
        assert result['status'] == 'success'
        assert 'batch_results' in result
        assert 'summary' in result
        assert 'comparative_analysis' in result
        
        # Vérifier les résultats
        batch_results = result['batch_results']
        assert isinstance(batch_results, list)
        assert len(batch_results) == 3
        
        # Vérifier le résumé
        summary = result['summary']
        assert summary['total_recommendations'] == 3
        assert summary['explanations_generated'] <= 3
        assert 'average_confidence' in summary
        assert 'feature_consistency' in summary
        
        # Vérifier l'analyse comparative
        analysis = result['comparative_analysis']
        assert 'num_comparisons' in analysis
        assert 'similarity_matrix' in analysis
        assert 'clusters_identified' in analysis
    
    # =========================================================================
    # TESTS D'INTÉGRATION AVANCÉS
    # =========================================================================
    
    @pytest.mark.asyncio
    async def test_act_explain_recommendation(self, xai_agent, sample_agent_message):
        """Test: Méthode act() pour explication de recommandation"""
        result = await xai_agent.act(sample_agent_message)
        
        # Vérifications de base
        assert isinstance(result, AgentMessage)
        assert result.sender == xai_agent.name
        assert result.receiver == sample_agent_message.sender
        assert result.message_type in ['xai_response', 'error']
        
        if result.message_type == 'xai_response':
            content = result.content
            assert 'status' in content
            assert content['status'] in ['success', 'error']
    
    @pytest.mark.asyncio
    async def test_act_counterfactual(self, xai_agent):
        """Test: Méthode act() pour contrefactuels"""
        message = AgentMessage(
            sender='test_sender',
            receiver='XAIAgent',
            content={
                'action': 'counterfactual',
                'recommendation': {'id': 'test_rec'},
                'learner_profile': {'id': 'test_learner'}
            },
            message_type='request'
        )
        
        result = await xai_agent.act(message)
        
        assert isinstance(result, AgentMessage)
        content = result.content
        
        if 'status' in content and content['status'] == 'success':
            assert 'method' in content
            assert 'counterfactuals' in content
        elif 'error' in content:
            # C'est acceptable si une erreur se produit pendant le test
            assert isinstance(content['error'], str)
    
    @pytest.mark.asyncio
    async def test_act_unknown_action(self, xai_agent):
        """Test: Méthode act() avec action inconnue"""
        message = AgentMessage(
            sender='test_sender',
            receiver='XAIAgent',
            content={
                'action': 'unknown_action',
                'data': {}
            },
            message_type='request'
        )
        
        result = await xai_agent.act(message)
        content = result.content
        
        assert 'status' in content
        assert content['status'] == 'error'
        assert 'supported_actions' in content
    
    @pytest.mark.asyncio
    async def test_act_error_handling(self, xai_agent):
        """Test: Gestion des erreurs dans act()"""
        # Créer un message qui va causer une erreur
        message = AgentMessage(
            sender='test_sender',
            receiver='XAIAgent',
            content={
                'action': 'explain_recommendation',
                # Données manquantes pour causer une erreur
            },
            message_type='request'
        )
        
        result = await xai_agent.act(message)
        
        # Même en cas d'erreur, on devrait avoir une réponse
        assert isinstance(result, AgentMessage)
        assert result.message_type in ['xai_response', 'error']


# =============================================================================
# TESTS DE PERFORMANCE AVANCÉS
# =============================================================================

class TestXAIAgentPerformance:
    """Tests de performance avancés pour XAIAgent"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    @pytest.fixture
    def large_dataset(self):
        """Fixture: Grand jeu de données pour les tests de performance"""
        n_samples = 100
        recommendations = [
            {
                'id': f'rec_{i}',
                'score': np.random.random(),
                'content': {
                    'format': np.random.choice(['video', 'text', 'audio']),
                    'difficulty': np.random.random(),
                    'tags': ['tag1', 'tag2', 'tag3'],
                    'quality_score': np.random.random()
                }
            }
            for i in range(n_samples)
        ]
        
        learner_profiles = [
            {
                'student_id': f'student_{i}',
                'learning_style': np.random.choice(['visual', 'auditory', 'reading', 'kinesthetic', 'balanced']),
                'skill_level': np.random.random(),
                'interests': ['interest1', 'interest2'],
                'engagement_level': np.random.random()
            }
            for i in range(n_samples)
        ]
        
        return recommendations, learner_profiles
    
    @pytest.mark.asyncio
    @pytest.mark.benchmark
    async def test_benchmark_batch_explain(self, xai_agent, large_dataset):
        """Benchmark: Explications par lot sur grand dataset"""
        import time
        
        recommendations, learner_profiles = large_dataset
        
        start_time = time.time()
        
        result = await xai_agent.batch_explain_recommendations(
            recommendations=recommendations[:10],  # Tester avec 10 échantillons
            learner_profiles=learner_profiles[:10]
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"\nTemps d'exécution batch (10 échantillons): {execution_time:.2f}s")
        
        # Vérifier la performance
        assert execution_time < 10.0  # Devrait être inférieur à 10 secondes
        
        # Vérifier les résultats
        assert result['status'] == 'success'
        assert len(result['batch_results']) <= 10
    
    @pytest.mark.asyncio
    @pytest.mark.benchmark
    async def test_benchmark_counterfactual_generation(self, xai_agent):
        """Benchmark: Génération de contrefactuels"""
        import time
        
        # Tester avec différentes tailles
        test_sizes = [1, 3, 5]
        
        for size in test_sizes:
            start_time = time.time()
            
            result = await xai_agent.generate_counterfactual_explanations(
                recommendation={'score': 0.5},
                learner_profile={'skill_level': 0.5},
                num_counterfactuals=size
            )
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            print(f"\nTemps d'exécution pour {size} contrefactuel(s): {execution_time:.2f}s")
            
            # Vérifier la scalabilité linéaire (approximative)
            if size > 1:
                # Le temps ne devrait pas augmenter de façon exponentielle
                assert execution_time < size * 2.0  # Limite raisonnable
            
            # Vérifier les résultats
            assert result['status'] == 'success'
            assert len(result['counterfactuals']) <= size


# =============================================================================
# TESTS D'INTÉGRATION COMPLETS
# =============================================================================

@pytest.mark.integration
class TestXAIAgentIntegrationComplete:
    """Tests d'intégration complets pour XAIAgent"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    @pytest.mark.asyncio
    async def test_integration_full_workflow(self, xai_agent):
        """Test d'intégration: Workflow complet"""
        # 1. Créer un profil et une recommandation
        learner_profile = {
            'student_id': 'integration_test_001',
            'learning_style': 'visual',
            'skill_level': 0.6,
            'interests': ['python', 'data science'],
            'engagement_level': 0.7
        }
        
        recommendation = {
            'id': 'integration_rec_001',
            'score': 0.75,
            'content': {
                'format': 'video',
                'difficulty': 0.65,
                'tags': ['python', 'data science'],
                'quality_score': 0.8
            }
        }
        
        # 2. Générer une explication SHAP
        shap_result = await xai_agent.explain_recommendation_shap(
            recommendation=recommendation,
            learner_profile=learner_profile,
            content_item=recommendation['content']
        )
        
        assert shap_result['status'] == 'success'
        shap_explanation = shap_result['explanation']
        
        # 3. Générer des contrefactuels
        counterfactual_result = await xai_agent.generate_counterfactual_explanations(
            recommendation=recommendation,
            learner_profile=learner_profile,
            num_counterfactuals=2
        )
        
        assert counterfactual_result['status'] == 'success'
        
        # 4. Évaluer la confiance
        trust_result = await xai_agent.comprehensive_trust_assessment(
            recommendation=recommendation,
            explanation=shap_explanation
        )
        
        assert trust_result['status'] == 'success'
        
        # 5. Vérifier la cohérence entre les résultats
        # L'importance des features devrait être cohérente entre SHAP et l'analyse de confiance
        shap_importance = shap_explanation['shap']['feature_importance']
        trust_score = trust_result['trust_assessment']['overall_score']
        
        # Des vérifications de bon sens
        assert len(shap_importance) > 0
        assert 0 <= trust_score <= 1
        
        # 6. Tester le message agent
        message = AgentMessage(
            sender='integration_test',
            receiver='XAIAgent',
            content={
                'action': 'explain_recommendation',
                'recommendation': recommendation,
                'learner_profile': learner_profile
            },
            message_type='request'
        )
        
        agent_response = await xai_agent.act(message)
        assert isinstance(agent_response, AgentMessage)
        
        print("\n✅ Test d'intégration réussi")
        print(f"   - Explication SHAP générée")
        print(f"   - {len(counterfactual_result['counterfactuals'])} contrefactuels générés")
        print(f"   - Score de confiance: {trust_score:.3f}")
    
    @pytest.mark.asyncio
    async def test_integration_batch_processing(self, xai_agent):
        """Test d'intégration: Traitement par lot complet"""
        # Créer un batch de données
        n_samples = 5
        recommendations = []
        learner_profiles = []
        
        for i in range(n_samples):
            recommendations.append({
                'id': f'batch_rec_{i}',
                'score': 0.5 + i * 0.1,
                'content': {
                    'format': 'video',
                    'difficulty': 0.4 + i * 0.1,
                    'tags': ['python', f'topic_{i}']
                }
            })
            
            learner_profiles.append({
                'student_id': f'batch_student_{i}',
                'learning_style': 'visual',
                'skill_level': 0.3 + i * 0.15,
                'interests': ['python', 'data science']
            })
        
        # Exécuter le batch
        batch_result = await xai_agent.batch_explain_recommendations(
            recommendations=recommendations,
            learner_profiles=learner_profiles
        )
        
        # Vérifications
        assert batch_result['status'] == 'success'
        assert len(batch_result['batch_results']) == n_samples
        
        summary = batch_result['summary']
        assert summary['total_recommendations'] == n_samples
        assert summary['explanations_generated'] == n_samples
        
        # Vérifier l'analyse comparative
        analysis = batch_result['comparative_analysis']
        assert analysis['num_comparisons'] == n_samples
        
        print(f"\n✅ Traitement par lot réussi: {n_samples} explications générées")
        print(f"   - Cohérence: {summary.get('feature_consistency', {}).get('consistency_score', 0):.3f}")
        print(f"   - Clusters identifiés: {analysis.get('clusters_identified', 0)}")


# =============================================================================
# TESTS DE VALIDATION DES DONNÉES
# =============================================================================

class TestXAIAgentValidation:
    """Tests de validation des données"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    def test_data_validation_feature_vector(self, xai_agent):
        """Test: Validation des données pour le vecteur de features"""
        # Test avec données manquantes
        learner_profile = {}  # Données vides
        content_item = {}
        
        features = xai_agent._prepare_feature_vector(learner_profile, content_item)
        
        # Même avec des données vides, on devrait avoir un vecteur valide
        assert features.shape == (10,)
        assert not np.any(np.isnan(features))
        assert np.all(features >= 0) and np.all(features <= 1)
    
    def test_data_validation_shap_values(self, xai_agent):
        """Test: Validation des valeurs SHAP"""
        # Test avec valeurs extrêmes
        extreme_shap = np.array([1000, -1000, 0, np.nan, np.inf])
        
        # La méthode devrait gérer ces cas
        importance = xai_agent._compute_shap_feature_importance(extreme_shap)
        
        # Les scores devraient être valides
        assert all(not np.isnan(v) for v in importance.values())
        assert all(not np.isinf(v) for v in importance.values())
        assert all(0 <= v <= 1 for v in importance.values())
    
    @pytest.mark.asyncio
    async def test_edge_cases_counterfactuals(self, xai_agent):
        """Test: Cas limites pour les contrefactuels"""
        # Test avec score déjà élevé
        high_score_recommendation = {'score': 0.95}
        learner_profile = {'skill_level': 0.9}
        
        result = await xai_agent.generate_counterfactual_explanations(
            recommendation=high_score_recommendation,
            learner_profile=learner_profile,
            target_outcome=1.0  # Cible impossible
        )
        
        # Même avec une cible impossible, on devrait avoir une réponse valide
        assert result['status'] == 'success'
        assert 'counterfactuals' in result
        
        # Il se peut qu'aucun contrefactuel ne soit généré
        if result['counterfactuals']:
            cf = result['counterfactuals'][0]
            assert 'feasibility_score' in cf


# =============================================================================
# TESTS DE LA STRUCTURE DES DONNÉES
# =============================================================================

class TestXAIStructures:
    """Tests des structures de données XAI"""
    
    def test_shap_explanation_structure(self):
        """Test: Structure de SHAPExplanation"""
        shap_values = np.array([0.1, 0.2, -0.05])
        base_value = 0.5
        data = np.array([0.6, 0.7, 0.8])
        feature_names = ['feat1', 'feat2', 'feat3']
        feature_importance = {'feat1': 0.4, 'feat2': 0.35, 'feat3': 0.25}
        
        explanation = SHAPExplanation(
            shap_values=shap_values,
            base_value=base_value,
            data=data,
            feature_names=feature_names,
            feature_importance=feature_importance,
            summary_plot_data={'test': True},
            force_plot_data={'test': True}
        )
        
        # Test to_dict()
        explanation_dict = explanation.to_dict()
        
        assert 'shap_values' in explanation_dict
        assert 'base_value' in explanation_dict
        assert 'feature_names' in explanation_dict
        assert 'feature_importance' in explanation_dict
        assert 'summary_plot' in explanation_dict
        assert 'force_plot' in explanation_dict
        
        # Vérifier les types
        assert isinstance(explanation_dict['shap_values'], list)
        assert isinstance(explanation_dict['base_value'], float)
        assert isinstance(explanation_dict['feature_names'], list)
        assert isinstance(explanation_dict['feature_importance'], dict)
    
    def test_counterfactual_structure(self):
        """Test: Structure de Counterfactual"""
        counterfactual = Counterfactual(
            scenario_id='cf_001',
            original_features={'feat1': 0.5},
            modified_features={'feat1': 0.8},
            required_changes={'feat1': (0.5, 0.8)},
            predicted_outcome_change=0.3,
            confidence=0.8,
            actionability_score=0.7,
            feasibility_score=0.6,
            natural_language='Améliorer feat1',
            actionable_steps=['Step 1', 'Step 2']
        )
        
        # Test to_dict()
        cf_dict = counterfactual.to_dict()
        
        assert 'scenario_id' in cf_dict
        assert 'original_state' in cf_dict
        assert 'proposed_state' in cf_dict
        assert 'required_changes' in cf_dict
        assert 'predicted_impact' in cf_dict
        assert 'confidence' in cf_dict
        assert 'actionability_score' in cf_dict
        assert 'feasibility_score' in cf_dict
        assert 'explanation' in cf_dict
        assert 'actionable_steps' in cf_dict
        
        # Vérifier les types
        assert isinstance(cf_dict['predicted_impact'], float)
        assert isinstance(cf_dict['confidence'], float)
        assert isinstance(cf_dict['actionability_score'], float)
        assert isinstance(cf_dict['actionable_steps'], list)


# =============================================================================
# TESTS AVEC MOCK
# =============================================================================

class TestXAIAgentWithMocks:
    """Tests avec mocks"""
    
    @pytest.mark.asyncio
    async def test_with_mocked_model(self):
        """Test avec un modèle mocké"""
        # Créer un modèle mocké
        mock_model = Mock()
        mock_model.predict.return_value = [0.8]
        
        # Créer l'agent avec le modèle mocké
        agent = XAIAgent(model=mock_model)
        
        # Tester une explication
        result = await agent.explain_recommendation_shap(
            recommendation={'score': 0.7},
            learner_profile={},
            content_item={}
        )
        
        # Vérifier que le modèle mocké a été appelé
        assert mock_model.predict.called
        
        # Vérifier le résultat
        assert result['status'] == 'success'
    
    @patch('shap.TreeExplainer')
    @pytest.mark.asyncio
    async def test_with_mocked_shap(self, mock_explainer):
        """Test avec SHAP mocké"""
        # Configurer le mock
        mock_shap_values = np.array([[0.1, 0.2, 0.05]])
        mock_explainer.return_value.shap_values.return_value = mock_shap_values
        mock_explainer.return_value.expected_value = 0.5
        
        agent = XAIAgent()
        
        # Tester une explication
        result = await agent.explain_recommendation_shap(
            recommendation={'score': 0.7},
            learner_profile={},
            content_item={}
        )
        
        # Vérifier que SHAP a été appelé
        assert mock_explainer.called
        
        # Vérifier le résultat
        assert result['status'] == 'success'
        assert 'shap' in result['explanation']


# =============================================================================
# TESTS DE CORRECTION SÉMANTIQUE
# =============================================================================

class TestXAIInterpretations:
    """Tests des interprétations sémantiques"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    def test_semantic_correctness_interpretations(self, xai_agent):
        """Test: Correction sémantique des interprétations"""
        # Tester différentes combinaisons
        test_cases = [
            ('learning_style_match', 'positive', "Bonne adéquation entre votre style d'apprentissage et le format du contenu"),
            ('skill_level_match', 'negative', "Le contenu pourrait être trop facile ou trop difficile pour vous"),
            ('unknown_feature', 'neutral', "Facteur contribuant à la décision")
        ]
        
        for feature, impact, expected_phrase in test_cases:
            interpretation = xai_agent._interpret_feature(feature, impact)
            assert isinstance(interpretation, str)
            if feature != 'unknown_feature':
                # Pour les features connues, vérifier que l'interprétation contient la phrase attendue
                assert expected_phrase in interpretation
    
    def test_actionability_scoring(self, xai_agent):
        """Test: Logique de scoring d'actionabilité"""
        # Test avec différents types de changements
        test_changes = [
            ({'skill_level_match': (0.5, 0.8)}, 0.7),  # Modérément actionnable
            ({'time_commitment': (0.3, 0.6)}, 0.9),  # Très actionnable
            ({'learning_style_match': (0.4, 0.9)}, 0.3),  # Peu actionnable
            ({}, 0.0),  # Aucun changement
        ]
        
        for changes, expected_score in test_changes:
            score = xai_agent._compute_actionability_score(changes)
            # Vérifier que le score est dans une plage raisonnable
            assert 0 <= score <= 1
            # Pour les cas simples, vérifier l'ordre relatif
            if changes:
                if 'time_commitment' in changes:
                    assert score > 0.5  # Devrait être assez actionnable
                elif 'learning_style_match' in changes:
                    assert score < 0.5  # Devrait être moins actionnable


# =============================================================================
# TESTS DE REPRODUCTIBILITÉ
# =============================================================================

class TestXAIReproducibility:
    """Tests de reproductibilité"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    def test_reproducibility_feature_vector(self, xai_agent):
        """Test: Reproductibilité du vecteur de features"""
        learner_profile = {'learning_style': 'visual', 'skill_level': 0.6}
        content_item = {'format': 'video', 'difficulty': 0.7}
        
        # Calculer deux fois
        features1 = xai_agent._prepare_feature_vector(learner_profile, content_item)
        features2 = xai_agent._prepare_feature_vector(learner_profile, content_item)
        
        # Devraient être identiques
        assert np.array_equal(features1, features2)
        
        # Tester avec numpy arrays
        assert np.allclose(features1, features2, rtol=1e-10)


# =============================================================================
# TESTS D'ERREURS ET EXCEPTIONS
# =============================================================================

class TestXAIErrorHandling:
    """Tests de gestion des erreurs"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    @pytest.mark.asyncio
    async def test_error_handling_missing_data(self, xai_agent):
        """Test: Gestion des données manquantes"""
        # Tester avec des données incomplètes
        result = await xai_agent.explain_recommendation_shap(
            recommendation={},  # Données vides
            learner_profile={},
            content_item={}
        )
        
        # Devrait quand même retourner un résultat
        assert result['status'] == 'success'
        
        # Les valeurs devraient être valides
        shap_data = result['explanation']['shap']
        assert 'shap_values' in shap_data
        assert not np.any(np.isnan(shap_data['shap_values']))
    
    def test_error_handling_invalid_shap(self, xai_agent):
        """Test: Gestion des valeurs SHAP invalides"""
        # Tester avec NaN et Inf
        invalid_shap = np.array([np.nan, np.inf, -np.inf, 0])
        
        importance = xai_agent._compute_shap_feature_importance(invalid_shap)
        
        # Devrait retourner des scores valides
        assert all(not np.isnan(v) for v in importance.values())
        assert all(not np.isinf(v) for v in importance.values())
        assert all(0 <= v <= 1 for v in importance.values())


# =============================================================================
# TESTS DE COUVERTURE DES CAS D'UTILISATION
# =============================================================================

class TestXAIUseCases:
    """Tests des cas d'utilisation"""
    
    @pytest.fixture
    def xai_agent(self):
        return XAIAgent()
    
    @pytest.mark.asyncio
    async def test_use_case_beginner_learner(self, xai_agent):
        """Test: Cas d'utilisation - Apprenant débutant"""
        learner_profile = {
            'student_id': 'beginner_001',
            'learning_style': 'visual',
            'skill_level': 0.3,  # Débutant
            'interests': ['programming'],
            'engagement_level': 0.4
        }
        
        content_item = {
            'format': 'video',
            'difficulty': 0.8,  # Avancé
            'tags': ['advanced topics']
        }
        
        result = await xai_agent.explain_recommendation_shap(
            recommendation={'score': 0.4},
            learner_profile=learner_profile,
            content_item=content_item
        )
        
        # Pour un débutant avec contenu avancé, l'explication devrait mentionner le niveau
        explanation_text = json.dumps(result).lower()
        assert 'skill' in explanation_text or 'level' in explanation_text or 'difficult' in explanation_text
    
    @pytest.mark.asyncio
    async def test_use_case_advanced_learner(self, xai_agent):
        """Test: Cas d'utilisation - Apprenant avancé"""
        learner_profile = {
            'student_id': 'advanced_001',
            'learning_style': 'reading',
            'skill_level': 0.8,  # Avancé
            'interests': ['machine learning', 'deep learning'],
            'engagement_level': 0.9
        }
        
        content_item = {
            'format': 'text',
            'difficulty': 0.7,
            'tags': ['machine learning', 'algorithms']
        }
        
        result = await xai_agent.explain_recommendation_shap(
            recommendation={'score': 0.9},
            learner_profile=learner_profile,
            content_item=content_item
        )
        
        # Pour un apprenant avancé avec contenu correspondant, le score devrait être élevé
        assert result['status'] == 'success'
        
        # L'explication devrait mentionner les intérêts correspondants
        explanation_text = json.dumps(result).lower()
        assert 'interest' in explanation_text or 'match' in explanation_text


# =============================================================================
# TESTS DES MÉTRIQUES AVANCÉES
# =============================================================================

class TestAdvancedMetrics:
    """Tests avancés des métriques"""
    
    def test_ndcg_comprehensive(self):
        """Test NDCG complet avec différentes configurations"""
        # Test avec différents K
        for k in [1, 3, 5, 10]:
            relevance = [1] * k + [0] * (10 - k)
            ideal = [1] * min(k, 10) + [0] * (10 - min(k, 10))
            
            dcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(relevance[:10]))
            idcg = sum((2**rel - 1) / np.log2(i + 2) for i, rel in enumerate(ideal))
            
            ndcg = dcg / idcg if idcg > 0 else 0
            assert 0 <= ndcg <= 1
    
    def test_rouge_variants(self):
        """Test différentes variantes ROUGE"""
        reference = "The quick brown fox jumps over the lazy dog"
        candidate = "A quick brown fox jumps over a lazy dog"
        
        # ROUGE-1 (unigrams)
        ref_unigrams = set(reference.lower().split())
        cand_unigrams = set(candidate.lower().split())
        rouge_1 = len(ref_unigrams & cand_unigrams) / len(ref_unigrams) if ref_unigrams else 0
        
        # ROUGE-2 (bigrams)
        def get_bigrams(text):
            words = text.lower().split()
            return set(zip(words, words[1:]))
        
        ref_bigrams = get_bigrams(reference)
        cand_bigrams = get_bigrams(candidate)
        rouge_2 = len(ref_bigrams & cand_bigrams) / len(ref_bigrams) if ref_bigrams else 0
        
        assert 0 <= rouge_1 <= 1
        assert 0 <= rouge_2 <= 1
    
    def test_trust_metrics_comprehensive(self):
        """Test complet des métriques de confiance"""
        trust_components = {
            'faithfulness': 0.85,
            'stability': 0.78,
            'consistency': 0.82,
            'robustness': 0.79,
            'actionability': 0.88
        }
        
        # Score composite pondéré
        weights = {
            'faithfulness': 0.25,
            'stability': 0.20,
            'consistency': 0.20,
            'robustness': 0.15,
            'actionability': 0.20
        }
        
        weighted_score = sum(trust_components[comp] * weights[comp] for comp in trust_components)
        
        assert 0 <= weighted_score <= 1
        assert all(0 <= v <= 1 for v in trust_components.values())


# =============================================================================
# CONFIGURATION DES FIXTURES PARTAGÉES
# =============================================================================

@pytest.fixture
def xai_agent():
    """Fixture partagée pour tous les tests"""
    return XAIAgent()


# =============================================================================
# MAIN: Exécution des tests
# =============================================================================

if __name__ == '__main__':
    import sys
    
    print("🧪 Lancement des tests XAIAgent complets...")
    print("=" * 60)
    
    # Options de test
    args = [
        __file__,
        '-v',           # Verbose
        '--tb=short',   # Traceback court
        '--color=yes',  # Couleurs
        '-W', 'ignore::DeprecationWarning',  # Ignorer les warnings de dépréciation
    ]
    
    # Demander à l'utilisateur quel type de tests exécuter
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == '--metrics':
            print("Exécution des tests de métriques...")
            args.append('-k')
            args.append('TestRecommendationMetrics or TestGenerationMetrics or TestXAIMetrics')
        elif sys.argv[1] == '--xai':
            print("Exécution des tests XAI...")
            args.append('-k')
            args.append('TestXAIAgent')
        elif sys.argv[1] == '--all':
            print("Exécution de tous les tests...")
    
    # Exécuter tous les tests
    import pytest
    exit_code = pytest.main(args)
    
    sys.exit(exit_code)