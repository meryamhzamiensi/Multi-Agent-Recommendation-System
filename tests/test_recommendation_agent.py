"""
Comprehensive Test Suite for Recommendation Agent
"""
import pytest
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, AsyncMock, patch, MagicMock
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.recommendation_agent import (
    RecommendationAgent,
    RecommendationMethod,
    DiversityStrategy,
    RecommendationMetric,
    AgentMessage,
    MessageType,
    RecommendationConfig,
    RecommendationResult,
    RecommendationMetrics,
    ContentFeatures,
    UserFeatures
)
from agents.base_agent import BaseAgent


class TestRecommendationAgent:
    """Comprehensive test suite for Recommendation Agent"""
    
    @pytest.fixture
    def agent(self):
        """Create a RecommendationAgent instance for testing"""
        return RecommendationAgent()
    
    @pytest.fixture
    def sample_user_profile(self):
        """Sample user profile for testing"""
        return {
            "user_id": "test_user_001",
            "cognitive_profile": {
                "learning_style": "visual",
                "attention_span": "medium",
                "memory_retention": 0.7
            },
            "skill_profile": {
                "current_level": "intermediate",
                "confidence_score": 0.65,
                "knowledge_gaps": ["advanced_algorithms", "neural_networks"],
                "strengths": ["python_basics", "data_structures"]
            },
            "behavioral_profile": {
                "engagement_level": "high",
                "motivation_level": "medium",
                "preferred_learning_times": ["morning"]
            },
            "interests_profile": {
                "primary_interests": ["machine_learning", "python", "data_science"],
                "secondary_interests": ["web_development", "algorithms"],
                "interest_intensity": {
                    "machine_learning": 0.9,
                    "python": 0.8,
                    "data_science": 0.7
                }
            },
            "interaction_history": {
                "completed_courses": ["python_basics", "intro_ml"],
                "average_rating": 4.2,
                "total_interactions": 45
            },
            "knowledge_state": {
                "python": 0.8,
                "machine_learning": 0.6,
                "data_structures": 0.7,
                "algorithms": 0.5
            },
            "demographics": {
                "age_group": "20-30",
                "education_level": "bachelor"
            }
        }
    
    @pytest.fixture
    def sample_content(self):
        """Sample content for testing"""
        return [
            {
                "id": "ml_basics",
                "title": "Machine Learning Basics",
                "type": "course",
                "difficulty": "intermediate",
                "estimated_duration": 120,
                "topics": ["machine_learning", "python", "algorithms"],
                "format": "video_interactive",
                "prerequisites": ["python_basics"],
                "learning_objectives": [
                    "Understand ML fundamentals",
                    "Implement basic algorithms"
                ],
                "engagement_metrics": {
                    "completion_rate": 0.85,
                    "average_rating": 4.5,
                    "popularity_score": 0.9
                },
                "quality_metrics": {
                    "content_quality": 0.8,
                    "instructor_quality": 0.9,
                    "practical_value": 0.85
                }
            },
            {
                "id": "deep_learning",
                "title": "Deep Learning Fundamentals",
                "type": "course",
                "difficulty": "advanced",
                "estimated_duration": 180,
                "topics": ["deep_learning", "neural_networks", "python"],
                "format": "interactive",
                "prerequisites": ["machine_learning", "linear_algebra"],
                "learning_objectives": [
                    "Understand neural networks",
                    "Implement deep learning models"
                ],
                "engagement_metrics": {
                    "completion_rate": 0.75,
                    "average_rating": 4.3,
                    "popularity_score": 0.8
                },
                "quality_metrics": {
                    "content_quality": 0.85,
                    "instructor_quality": 0.8,
                    "practical_value": 0.9
                }
            },
            {
                "id": "python_advanced",
                "title": "Advanced Python Programming",
                "type": "course",
                "difficulty": "advanced",
                "estimated_duration": 150,
                "topics": ["python", "programming", "software_engineering"],
                "format": "text_interactive",
                "prerequisites": ["python_basics"],
                "learning_objectives": [
                    "Master advanced Python features",
                    "Write production-ready code"
                ],
                "engagement_metrics": {
                    "completion_rate": 0.8,
                    "average_rating": 4.4,
                    "popularity_score": 0.85
                },
                "quality_metrics": {
                    "content_quality": 0.9,
                    "instructor_quality": 0.85,
                    "practical_value": 0.95
                }
            },
            {
                "id": "data_science_intro",
                "title": "Introduction to Data Science",
                "type": "course",
                "difficulty": "intermediate",
                "estimated_duration": 135,
                "topics": ["data_science", "python", "statistics"],
                "format": "mixed",
                "prerequisites": ["python_basics", "statistics_basics"],
                "learning_objectives": [
                    "Understand data science workflow",
                    "Perform data analysis"
                ],
                "engagement_metrics": {
                    "completion_rate": 0.88,
                    "average_rating": 4.6,
                    "popularity_score": 0.92
                },
                "quality_metrics": {
                    "content_quality": 0.85,
                    "instructor_quality": 0.9,
                    "practical_value": 0.88
                }
            },
            {
                "id": "web_dev_basics",
                "title": "Web Development Basics",
                "type": "course",
                "difficulty": "beginner",
                "estimated_duration": 90,
                "topics": ["web_development", "html", "css", "javascript"],
                "format": "video",
                "prerequisites": [],
                "learning_objectives": [
                    "Build basic web pages",
                    "Understand web technologies"
                ],
                "engagement_metrics": {
                    "completion_rate": 0.92,
                    "average_rating": 4.7,
                    "popularity_score": 0.95
                },
                "quality_metrics": {
                    "content_quality": 0.75,
                    "instructor_quality": 0.8,
                    "practical_value": 0.85
                }
            }
        ]
    
    @pytest.fixture
    def sample_message(self):
        """Create a sample AgentMessage"""
        return AgentMessage(
            sender="orchestrator",
            receiver="recommendation_agent",
            content={
                "action": "recommend_content",
                "user_profile": {},
                "available_content": []
            },
            message_type=MessageType.REQUEST,
            timestamp=datetime.now()
        )
    
    # ========== BASIC TESTS ==========
    
    def test_agent_initialization(self, agent):
        """Test agent initialization"""
        assert agent.name == "recommendation_agent"
        assert "hybrid_recommendation" in agent.capabilities
        assert "multi_armed_bandit" in agent.capabilities
        assert "cold_start_handling" in agent.capabilities
        assert agent.status.value == "idle"
        assert isinstance(agent.user_item_matrix, type(np.array([0])))  # Check sparse matrix
        assert len(agent.recommendation_history) == 0
    
    def test_agent_string_representation(self, agent):
        """Test string representation"""
        assert "RecommendationAgent" in str(agent)
        assert agent.name in str(agent)
    
    def test_agent_memory_operations(self, agent):
        """Test memory save and retrieve"""
        # Save to memory
        agent.save_to_memory("test_key", {"data": "test_value"})
        
        # Retrieve from memory
        value = agent.get_from_memory("test_key")
        assert value == {"data": "test_value"}
        
        # Test non-existent key
        assert agent.get_from_memory("non_existent") is None
    
    @pytest.mark.asyncio
    async def test_act_method_basic(self, agent, sample_message):
        """Test basic act method functionality"""
        response = await agent.act(sample_message)
        
        assert response is not None
        assert response.sender == agent.name
        assert response.receiver == sample_message.sender
        assert response.message_type == MessageType.RESPONSE
        
        # Check response content structure
        content = response.content
        assert "status" in content
        assert content["status"] in ["success", "error"]
    
    @pytest.mark.asyncio
    async def test_act_method_unknown_action(self, agent):
        """Test act method with unknown action"""
        message = AgentMessage(
            sender="orchestrator",
            receiver=agent.name,
            content={"action": "unknown_action"},
            message_type=MessageType.REQUEST
        )
        
        response = await agent.act(message)
        content = response.content
        
        assert content["status"] == "error"
        assert "unknown_action" in content["message"]
        assert "available_actions" in content
    
    # ========== RECOMMENDATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_recommend_advanced_content(self, agent, sample_user_profile, sample_content):
        """Test advanced content recommendation"""
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content,
            recommendation_config={
                "method": "hybrid",
                "num_recommendations": 3,
                "diversity_weight": 0.2,
                "exploration_rate": 0.1
            },
            context={"device": "desktop", "time_of_day": "morning"}
        )
        
        assert result["status"] == "success"
        assert "request_id" in result
        assert "result" in result
        assert "performance" in result
        
        # Check result structure
        rec_result = result["result"]
        assert "recommendations" in rec_result
        assert "metrics" in rec_result
        assert "explanation" in rec_result
        assert "alternatives" in rec_result
        assert "confidence_intervals" in rec_result
        
        # Check recommendations
        recommendations = rec_result["recommendations"]
        assert len(recommendations) == 3
        
        for rec in recommendations:
            assert "recommendation_id" in rec
            assert "content_id" in rec
            assert "title" in rec
            assert "rank" in rec
            assert "relevance_score" in rec
            assert 0 <= rec["relevance_score"] <= 1
            assert "score_components" in rec
            assert "reasoning_components" in rec
            assert "metadata" in rec
            assert "confidence" in rec
        
        # Check metrics
        metrics = rec_result["metrics"]
        assert "relevance_score" in metrics
        assert "personalization_score" in metrics
        assert "diversity_score" in metrics
        assert "novelty_score" in metrics
        
        # Check all metrics are between 0 and 1
        for key, value in metrics.items():
            assert 0 <= value <= 1
    
    @pytest.mark.asyncio
    async def test_recommend_content_based(self, agent, sample_user_profile, sample_content):
        """Test content-based recommendation"""
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content,
            recommendation_config={
                "method": "content_based",
                "num_recommendations": 2
            }
        )
        
        assert result["status"] == "success"
        assert result["performance"]["method"] == "content_based"
        
        rec_result = result["result"]
        assert len(rec_result["recommendations"]) == 2
    
    @pytest.mark.asyncio
    async def test_recommend_collaborative(self, agent, sample_user_profile, sample_content):
        """Test collaborative filtering recommendation"""
        # Mock collaborative scoring since it requires user-item matrix
        with patch.object(agent, '_collaborative_scoring', new_callable=AsyncMock) as mock_collab:
            mock_collab.return_value = np.array([0.7, 0.8, 0.6, 0.9, 0.5])
            
            result = await agent.recommend_advanced_content(
                user_profile=sample_user_profile,
                available_content=sample_content,
                recommendation_config={
                    "method": "collaborative_filtering",
                    "num_recommendations": 2
                }
            )
            
            assert result["status"] == "success"
            assert result["performance"]["method"] == "collaborative_filtering"
            mock_collab.assert_called()
    
    @pytest.mark.asyncio
    async def test_recommend_knowledge_based(self, agent, sample_user_profile, sample_content):
        """Test knowledge-based recommendation"""
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content,
            recommendation_config={
                "method": "knowledge_based",
                "num_recommendations": 2
            }
        )
        
        assert result["status"] == "success"
        assert result["performance"]["method"] == "knowledge_based"
        
        # Knowledge-based should prioritize filling knowledge gaps
        recommendations = result["result"]["recommendations"]
        assert len(recommendations) > 0
    
    @pytest.mark.asyncio
    async def test_recommend_with_different_diversity(self, agent, sample_user_profile, sample_content):
        """Test recommendation with different diversity weights"""
        diversity_levels = [0.0, 0.2, 0.5, 0.8]
        
        for diversity in diversity_levels:
            result = await agent.recommend_advanced_content(
                user_profile=sample_user_profile,
                available_content=sample_content,
                recommendation_config={
                    "method": "hybrid",
                    "num_recommendations": 3,
                    "diversity_weight": diversity
                }
            )
            
            assert result["status"] == "success"
            metrics = result["result"]["metrics"]
            
            # Higher diversity weight should increase diversity score
            if diversity > 0:
                assert metrics["diversity_score"] > 0
    
    @pytest.mark.asyncio
    async def test_recommend_with_context(self, agent, sample_user_profile, sample_content):
        """Test context-aware recommendation"""
        contexts = [
            {"device": "mobile", "time_of_day": "morning", "location": "home"},
            {"device": "desktop", "time_of_day": "evening", "location": "work"},
            {"device": "tablet", "time_of_day": "afternoon", "mood": "focused"}
        ]
        
        for context in contexts:
            result = await agent.recommend_advanced_content(
                user_profile=sample_user_profile,
                available_content=sample_content,
                recommendation_config={
                    "method": "context_aware",
                    "num_recommendations": 2
                },
                context=context
            )
            
            assert result["status"] == "success"
            assert len(result["result"]["recommendations"]) == 2
    
    # ========== EXPLANATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_explain_recommendation(self, agent, sample_user_profile, sample_content):
        """Test recommendation explanation"""
        # First get a recommendation
        rec_result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content[:2],
            recommendation_config={"num_recommendations": 1}
        )
        
        recommendation = rec_result["result"]["recommendations"][0]
        
        # Test different explanation types
        explanation_types = ["simple", "detailed", "comparative"]
        
        for exp_type in explanation_types:
            result = await agent.explain_recommendation(
                recommendation=recommendation,
                user_profile=sample_user_profile,
                explanation_type=exp_type
            )
            
            assert result["status"] == "success"
            assert result["explanation_type"] == exp_type
            assert "explanation" in result
            assert "metrics" in result
            assert "trust_score" in result
            assert 0 <= result["trust_score"] <= 1
    
    # ========== SIMILAR ITEMS TESTS ==========
    
    @pytest.mark.asyncio
    async def test_find_similar_items(self, agent, sample_content):
        """Test finding similar items"""
        target_content = sample_content[0]  # ML Basics
        
        result = await agent.find_similar_items(
            target_content=target_content,
            candidate_content=sample_content[1:],  # Exclude target
            similarity_metric="cosine",
            max_items=2,
            diversity_weight=0.3
        )
        
        assert result["status"] == "success"
        assert "target_content" in result
        assert "similar_items" in result
        assert "similarity_distribution" in result
        
        similar_items = result["similar_items"]
        assert len(similar_items) <= 2
        
        for item in similar_items:
            assert "content_id" in item
            assert "similarity_score" in item
            assert 0 <= item["similarity_score"] <= 1
            assert "similarity_reasons" in item
        
        # Check similarity distribution
        dist = result["similarity_distribution"]
        assert dist["min"] <= dist["max"]
        assert dist["min"] >= 0
        assert dist["max"] <= 1
    
    # ========== USER PROFILE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_get_user_recommendation_profile(self, agent, sample_user_profile):
        """Test user recommendation profile generation"""
        result = await agent.get_user_recommendation_profile(
            user_profile=sample_user_profile,
            history_window_days=30
        )
        
        assert result["status"] == "success"
        assert "profile" in result
        assert "insights" in result
        assert "recommendations" in result
        
        profile = result["profile"]
        assert "user_id" in profile
        assert "feature_analysis" in profile
        assert "preference_patterns" in profile
        assert "diversity_profile" in profile
        assert "novelty_seeking" in profile
        assert "engagement_patterns" in profile
        assert "optimal_recommendation_params" in profile
    
    # ========== EVALUATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_evaluate_recommendation_quality(self, agent, sample_content):
        """Test recommendation quality evaluation"""
        # Create sample recommendations
        recommendations = [
            {
                "content_id": sample_content[0]["id"],
                "relevance_score": 0.85,
                "rank": 1
            },
            {
                "content_id": sample_content[1]["id"],
                "relevance_score": 0.75,
                "rank": 2
            },
            {
                "content_id": sample_content[2]["id"],
                "relevance_score": 0.65,
                "rank": 3
            }
        ]
        
        # Simulate ground truth (user clicked on first item)
        ground_truth = {
            "clicks": [sample_content[0]["id"]],
            "ratings": {sample_content[0]["id"]: 4.5},
            "completions": []
        }
        
        evaluation_metrics = [
            RecommendationMetric.NDCG,
            RecommendationMetric.PRECISION,
            RecommendationMetric.RECALL,
            RecommendationMetric.DIVERSITY
        ]
        
        result = await agent.evaluate_recommendation_quality(
            recommendations=recommendations,
            ground_truth=ground_truth,
            evaluation_metrics=evaluation_metrics
        )
        
        assert result["status"] == "success"
        assert "evaluation_results" in result
        assert "overall_score" in result
        assert "evaluation_report" in result
        assert "strengths" in result
        assert "improvement_areas" in result
        
        # Check all requested metrics were calculated
        eval_results = result["evaluation_results"]
        for metric in evaluation_metrics:
            assert metric.value in eval_results
        
        # Check overall score
        assert 0 <= result["overall_score"] <= 1
    
    # ========== MODEL UPDATE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_update_recommendation_model(self, agent):
        """Test recommendation model update"""
        feedback_data = [
            {
                "user_id": "user_001",
                "content_id": "course_001",
                "interaction_type": "click",
                "rating": 4.5,
                "timestamp": datetime.now().isoformat(),
                "context": {"device": "desktop"}
            },
            {
                "user_id": "user_002",
                "content_id": "course_002",
                "interaction_type": "completion",
                "rating": 4.0,
                "timestamp": datetime.now().isoformat(),
                "context": {"device": "mobile"}
            }
        ]
        
        update_types = ["incremental", "full", "online"]
        
        for update_type in update_types[:1]:  # Test just incremental for speed
            result = await agent.update_recommendation_model(
                feedback_data=feedback_data,
                update_type=update_type
            )
            
            assert result["status"] == "success"
            assert result["update_type"] == update_type
            assert "update_results" in result
            assert "update_impact" in result
            assert "models_updated" in result
            assert "next_update_recommendation" in result
    
    # ========== A/B TESTING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_run_ab_test(self, agent):
        """Test A/B testing"""
        test_config = {
            "test_name": "recommendation_algorithm_test",
            "variations": {
                "control": {
                    "method": "content_based",
                    "diversity_weight": 0.1
                },
                "variant_a": {
                    "method": "hybrid",
                    "diversity_weight": 0.3
                },
                "variant_b": {
                    "method": "context_aware",
                    "diversity_weight": 0.2
                }
            },
            "group_sizes": {
                "control": 0.33,
                "variant_a": 0.33,
                "variant_b": 0.34
            },
            "duration_days": 7,
            "primary_metric": "engagement",
            "success_threshold": 0.05  # 5% improvement
        }
        
        result = await agent.run_ab_test(
            test_config=test_config,
            user_segment={"skill_level": "intermediate"}
        )
        
        assert result["status"] == "success"
        assert "test_id" in result
        assert "test_name" in result
        assert "results" in result
        assert "analysis" in result
        assert "winner" in result
        assert "recommendation" in result
    
    # ========== BATCH RECOMMENDATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_batch_recommend(self, agent, sample_user_profile, sample_content):
        """Test batch recommendations"""
        user_profiles = [sample_user_profile] * 3  # Three identical users
        
        result = await agent.batch_recommend(
            user_profiles=user_profiles,
            available_content=sample_content,
            batch_size=2
        )
        
        assert result["status"] == "success"
        assert "batch_id" in result
        assert "results" in result
        assert "statistics" in result
        
        results = result["results"]
        assert len(results) == 3
        
        stats = result["statistics"]
        assert stats["total"] == 3
        assert stats["successful"] >= 0
        assert stats["failed"] >= 0
        assert 0 <= stats["success_rate"] <= 1
    
    # ========== PARAMETER OPTIMIZATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_optimize_recommendation_parameters(self, agent):
        """Test parameter optimization"""
        result = await agent.optimize_recommendation_parameters(
            optimization_goal="engagement",
            user_segment={"skill_level": "intermediate"},
            optimization_method="bayesian"
        )
        
        assert result["status"] == "success"
        assert "optimization_goal" in result
        assert "optimal_parameters" in result
        assert "optimization_results" in result
        assert "validation_results" in result
        assert "improvement_estimate" in result
    
    # ========== INSIGHTS TESTS ==========
    
    @pytest.mark.asyncio
    async def test_get_recommendation_insights(self, agent):
        """Test recommendation insights generation"""
        # First generate some recommendation history
        for _ in range(5):
            agent.recommendation_history.append({
                "timestamp": datetime.now(),
                "user_id": f"user_{_}",
                "num_recommendations": 3,
                "method": "hybrid"
            })
        
        result = await agent.get_recommendation_insights(
            time_window_days=7,
            insight_type="performance"
        )
        
        assert result["status"] == "success"
        assert "insights" in result
        assert "summary" in result
        
        summary = result["summary"]
        assert "time_window_days" in summary
        assert "total_recommendations" in summary
        assert "unique_users" in summary
    
    # ========== COLD START TESTS ==========
    
    @pytest.mark.asyncio
    async def test_handle_cold_start(self, agent, sample_content):
        """Test cold start handling"""
        new_user_profile = {
            "user_id": "new_user_001",
            "interests": ["programming", "technology"],
            "demographics": {
                "age_group": "20-30",
                "education_level": "bachelor"
            }
            # Note: No interaction history
        }
        
        cold_start_strategies = ["popularity_based", "content_based", "hybrid"]
        
        for strategy in cold_start_strategies[:1]:  # Test just one for speed
            result = await agent.handle_cold_start(
                new_user_profile=new_user_profile,
                available_content=sample_content,
                cold_start_strategy=strategy
            )
            
            assert result["status"] == "success"
            assert result["cold_start_strategy"] == strategy
            assert result["is_cold_start"] == True
            assert "recommendations" in result
            assert "confidence_level" in result
            assert "explanation" in result
    
    # ========== CONTEXTUAL RECOMMENDATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_contextual_recommendation(self, agent, sample_user_profile, sample_content):
        """Test contextual recommendation"""
        context = {
            "device": "mobile",
            "time_of_day": "evening",
            "location": "home",
            "available_time": 30,  # minutes
            "mood": "relaxed"
        }
        
        result = await agent.contextual_recommendation(
            user_profile=sample_user_profile,
            available_content=sample_content,
            context=context,
            context_weight=0.3
        )
        
        assert result["status"] == "success"
        assert "context_used" in result
        assert "context_weight" in result
        assert "base_recommendations" in result
        assert "context_adjusted_recommendations" in result
        assert "context_impact" in result
    
    # ========== ERROR HANDLING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_recommendation_empty_content(self, agent, sample_user_profile):
        """Test recommendation with empty content"""
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=[],  # Empty content
            recommendation_config={"num_recommendations": 3}
        )
        
        # Should handle gracefully
        assert result["status"] in ["success", "error"]
    
    @pytest.mark.asyncio
    async def test_recommendation_invalid_config(self, agent, sample_user_profile, sample_content):
        """Test recommendation with invalid configuration"""
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content,
            recommendation_config={
                "method": "invalid_method",  # Invalid method
                "num_recommendations": -5  # Invalid number
            }
        )
        
        # Should handle gracefully
        assert result["status"] in ["success", "error"]
    
    # ========== PERFORMANCE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_performance_multiple_recommendations(self, agent, sample_user_profile, sample_content):
        """Test performance of multiple recommendations"""
        import time
        
        start_time = time.time()
        
        # Generate 3 recommendations
        for i in range(3):
            result = await agent.recommend_advanced_content(
                user_profile=sample_user_profile,
                available_content=sample_content,
                recommendation_config={
                    "num_recommendations": 3,
                    "method": "hybrid"
                }
            )
            assert result["status"] == "success"
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"\nGenerated 3 recommendation sets in {execution_time:.2f} seconds")
        
        # Should complete in reasonable time
        assert execution_time < 10.0  # 10 seconds maximum
    
    @pytest.mark.asyncio
    async def test_memory_usage_tracking(self, agent, sample_user_profile, sample_content):
        """Test memory usage tracking"""
        initial_memory_count = len(agent.memory)
        
        # Generate some recommendations to store in memory
        for i in range(3):
            await agent.recommend_advanced_content(
                user_profile=sample_user_profile,
                available_content=sample_content,
                recommendation_config={
                    "num_recommendations": 2,
                    "method": "content_based"
                }
            )
        
        # Check memory increased
        assert len(agent.memory) >= initial_memory_count + 3
        
        # Clear memory with pattern
        agent.clear_memory(pattern="recommendation_")
        assert len(agent.memory) <= initial_memory_count + 1  # Some internal state may remain
    
    # ========== INTEGRATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_integration_with_base_agent(self, agent):
        """Test integration with BaseAgent parent class"""
        # Test inherited methods
        assert hasattr(agent, 'save_to_memory')
        assert hasattr(agent, 'get_from_memory')
        assert hasattr(agent, 'add_message_to_history')
        assert hasattr(agent, 'get_performance_report')
        
        # Test message handling
        message = AgentMessage(
            sender="test_sender",
            receiver=agent.name,
            content={"action": "explain_recommendation", "recommendation": {}},
            message_type=MessageType.REQUEST
        )
        
        agent.add_message_to_history(message)
        recent_messages = agent.get_recent_messages(1)
        assert len(recent_messages) == 1
        assert recent_messages[0]["message"] == message
    
    @pytest.mark.asyncio
    async def test_performance_report_generation(self, agent, sample_user_profile, sample_content):
        """Test performance report generation"""
        # Generate some recommendations to have metrics
        await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content,
            recommendation_config={"num_recommendations": 3}
        )
        
        # Get performance report
        report = agent.get_performance_report()
        
        assert report is not None
        assert "agent_name" in report
        assert "role" in report
        assert "status" in report
        assert "messages_processed" in report
        assert "recommendation_metrics" in report
        
        # Check recommendation metrics
        rec_metrics = report["recommendation_metrics"]
        assert "total_recommendations_generated" in rec_metrics
        assert "avg_execution_time" in rec_metrics
        assert "cache_hit_rate" in rec_metrics
        
        # Should have generated at least 1 recommendation
        assert rec_metrics["total_recommendations_generated"] >= 1
    
    # ========== EDGE CASE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_empty_user_profile(self, agent, sample_content):
        """Test with empty user profile"""
        result = await agent.recommend_advanced_content(
            user_profile={},  # Empty profile
            available_content=sample_content,
            recommendation_config={"num_recommendations": 2}
        )
        
        # Should handle gracefully
        assert result["status"] == "success"
        assert len(result["result"]["recommendations"]) == 2
    
    @pytest.mark.asyncio
    async def test_single_content_item(self, agent, sample_user_profile):
        """Test with only one content item"""
        single_content = [{
            "id": "single_course",
            "title": "Single Course",
            "type": "course",
            "difficulty": "intermediate",
            "topics": ["general"],
            "format": "mixed"
        }]
        
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=single_content,
            recommendation_config={"num_recommendations": 3}  # Request more than available
        )
        
        assert result["status"] == "success"
        rec_result = result["result"]
        assert len(rec_result["recommendations"]) == 1  # Should only recommend what's available
        assert rec_result["recommendations"][0]["content_id"] == "single_course"
    
    @pytest.mark.asyncio
    async def test_large_content_set(self, agent, sample_user_profile):
        """Test with large content set"""
        # Create many content items
        large_content = []
        for i in range(50):
            content = {
                "id": f"course_{i}",
                "title": f"Course {i}",
                "type": "course",
                "difficulty": "intermediate" if i % 2 == 0 else "advanced",
                "estimated_duration": 60 + (i * 5),
                "topics": [f"topic_{i % 10}"],
                "format": "mixed",
                "engagement_metrics": {"completion_rate": 0.8},
                "quality_metrics": {"overall_score": 0.7}
            }
            large_content.append(content)
        
        result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=large_content,
            recommendation_config={
                "num_recommendations": 5,
                "method": "hybrid",
                "diversity_weight": 0.3
            }
        )
        
        assert result["status"] == "success"
        rec_result = result["result"]
        assert len(rec_result["recommendations"]) == 5
        assert rec_result["metrics"]["diversity_score"] > 0
    
    # ========== DATA VALIDATION TESTS ==========
    
    def test_recommendation_config_validation(self):
        """Test RecommendationConfig validation"""
        # Valid config
        valid_config = RecommendationConfig(
            method=RecommendationMethod.HYBRID,
            num_recommendations=10,
            diversity_weight=0.2,
            exploration_rate=0.1
        )
        assert valid_config.method == RecommendationMethod.HYBRID
        assert valid_config.num_recommendations == 10
        
        # Invalid config (should raise validation error)
        with pytest.raises(Exception):
            RecommendationConfig(
                method="invalid_method",  # Invalid method
                num_recommendations=0,  # Invalid number
                diversity_weight=1.5,  # Out of range
                exploration_rate=-0.1  # Negative
            )
    
    # ========== FINAL COMPREHENSIVE TEST ==========
    
    @pytest.mark.asyncio
    async def test_comprehensive_workflow(self, agent, sample_user_profile, sample_content):
        """Test complete workflow from recommendation to evaluation"""
        print("\n" + "="*60)
        print("COMPREHENSIVE RECOMMENDATION WORKFLOW TEST")
        print("="*60)
        
        # 1. Generate personalized recommendations
        print("1. Generating personalized recommendations...")
        rec_result = await agent.recommend_advanced_content(
            user_profile=sample_user_profile,
            available_content=sample_content,
            recommendation_config={
                "method": "hybrid",
                "num_recommendations": 3,
                "diversity_weight": 0.2,
                "exploration_rate": 0.1
            },
            context={"device": "desktop", "time_of_day": "morning"}
        )
        assert rec_result["status"] == "success"
        
        request_id = rec_result["request_id"]
        recommendations = rec_result["result"]["recommendations"]
        print(f"   ✓ Recommendations generated: {request_id}")
        print(f"   - Number of recommendations: {len(recommendations)}")
        print(f"   - Average relevance score: {rec_result['result']['metrics']['relevance_score']:.2f}")
        
        # 2. Explain a recommendation
        print("2. Explaining a recommendation...")
        if recommendations:
            explanation_result = await agent.explain_recommendation(
                recommendation=recommendations[0],
                user_profile=sample_user_profile,
                explanation_type="detailed"
            )
            assert explanation_result["status"] == "success"
            print(f"   ✓ Explanation generated (trust score: {explanation_result['trust_score']:.2f})")
        
        # 3. Find similar items
        print("3. Finding similar items...")
        similar_result = await agent.find_similar_items(
            target_content=sample_content[0],
            candidate_content=sample_content[1:],
            similarity_metric="cosine",
            max_items=2,
            diversity_weight=0.3
        )
        assert similar_result["status"] == "success"
        print(f"   ✓ Similar items found: {len(similar_result['similar_items'])}")
        
        # 4. Get user recommendation profile
        print("4. Getting user recommendation profile...")
        profile_result = await agent.get_user_recommendation_profile(
            user_profile=sample_user_profile,
            history_window_days=30
        )
        assert profile_result["status"] == "success"
        print(f"   ✓ User profile generated")
        
        # 5. Evaluate recommendation quality
        print("5. Evaluating recommendation quality...")
        ground_truth = {
            "clicks": [sample_content[0]["id"]],
            "ratings": {sample_content[0]["id"]: 4.5},
            "completions": []
        }
        
        evaluation_result = await agent.evaluate_recommendation_quality(
            recommendations=recommendations,
            ground_truth=ground_truth,
            evaluation_metrics=[
                RecommendationMetric.NDCG,
                RecommendationMetric.PRECISION,
                RecommendationMetric.DIVERSITY
            ]
        )
        assert evaluation_result["status"] == "success"
        print(f"   ✓ Quality evaluated: {evaluation_result['overall_score']:.2f}")
        
        # 6. Handle cold start
        print("6. Handling cold start...")
        new_user = {
            "user_id": "new_user_001",
            "interests": ["programming", "technology"],
            "demographics": {"age_group": "20-30"}
        }
        
        cold_start_result = await agent.handle_cold_start(
            new_user_profile=new_user,
            available_content=sample_content,
            cold_start_strategy="hybrid"
        )
        assert cold_start_result["status"] == "success"
        print(f"   ✓ Cold start handled: {cold_start_result['cold_start_strategy']}")
        
        # 7. Get recommendation insights
        print("7. Getting recommendation insights...")
        insights_result = await agent.get_recommendation_insights(
            time_window_days=7,
            insight_type="performance"
        )
        assert insights_result["status"] == "success"
        print(f"   ✓ Insights generated")
        
        # 8. Get performance report
        print("8. Getting performance report...")
        performance_report = agent.get_performance_report()
        assert performance_report is not None
        print(f"   ✓ Performance report generated")
        print(f"   - Total recommendations: {performance_report['recommendation_metrics']['total_recommendations_generated']}")
        print(f"   - Avg execution time: {performance_report['recommendation_metrics']['avg_execution_time']:.2f}s")
        
        print("\n✅ All workflow steps completed successfully!")
        print("="*60)


# ========== TEST RUNNER ==========
if __name__ == "__main__":
    """Run tests directly"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Recommendation Agent tests")
    parser.add_argument("--test", type=str, help="Specific test to run")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--performance", action="store_true", help="Run performance tests")
    
    args = parser.parse_args()
    
    # Create test instance
    test_instance = TestRecommendationAgent()
    agent = test_instance.agent()
    
    if args.test:
        # Run specific test
        test_method = getattr(test_instance, args.test, None)
        if test_method and callable(test_method):
            print(f"\n🧪 Running test: {args.test}")
            asyncio.run(test_method(agent))
        else:
            print(f"❌ Test '{args.test}' not found")
    elif args.performance:
        # Run performance tests
        print("\n" + "="*60)
        print("RUNNING PERFORMANCE TESTS")
        print("="*60)
        
        asyncio.run(test_instance.test_performance_multiple_recommendations(
            agent, 
            test_instance.sample_user_profile(),
            test_instance.sample_content()
        ))
        
    else:
        # Run all tests
        print("\n" + "="*60)
        print("RUNNING ALL RECOMMENDATION AGENT TESTS")
        print("="*60)
        
        # Run pytest programmatically
        pytest.main([
            __file__,
            "-v" if args.verbose else "",
            "--tb=short",
            "-x"  # Stop on first failure
        ])