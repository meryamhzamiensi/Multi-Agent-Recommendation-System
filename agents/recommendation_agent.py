"""
Advanced Recommendation Agent - Intelligent Personalized Content Recommendation
"""
from typing import Dict, Any, List, Optional, Tuple, Set
from datetime import datetime, timedelta
from enum import Enum
from dataclasses import dataclass
from pydantic import BaseModel, Field
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cosine, euclidean
import pandas as pd
import asyncio
from collections import defaultdict, Counter
import json

from agents.base_agent import BaseAgent, AgentMessage, MessageType
from utils.logger import setup_logger
from utils.embeddings import embedding_manager
from config import settings


class RecommendationMethod(str, Enum):
    """Recommendation algorithms"""
    CONTENT_BASED = "content_based"
    COLLABORATIVE_FILTERING = "collaborative_filtering"
    HYBRID = "hybrid"
    DEEP_LEARNING = "deep_learning"
    KNOWLEDGE_BASED = "knowledge_based"
    CONTEXT_AWARE = "context_aware"
    MULTI_ARMED_BANDIT = "multi_armed_bandit"


class DiversityStrategy(str, Enum):
    """Diversity strategies"""
    SERENDIPITY = "serendipity"
    NOVELTY = "novelty"
    CATALOG_COVERAGE = "catalog_coverage"
    PERSONALIZED_DIVERSITY = "personalized_diversity"
    TEMPORAL_DIVERSITY = "temporal_diversity"


class RecommendationMetric(str, Enum):
    """Recommendation evaluation metrics"""
    NDCG = "ndcg"
    PRECISION = "precision"
    RECALL = "recall"
    MRR = "mrr"
    COVERAGE = "coverage"
    DIVERSITY = "diversity"
    NOVELTY = "novelty"
    SERENDIPITY = "serendipity"


@dataclass
class RecommendationMetrics:
    """Comprehensive recommendation metrics"""
    relevance_score: float
    personalization_score: float
    diversity_score: float
    novelty_score: float
    coverage_score: float
    confidence_score: float
    actionability_score: float


@dataclass
class ContentFeatures:
    """Features for content-based recommendation"""
    topic_embedding: np.ndarray
    difficulty_level: float
    estimated_duration: int
    content_type: str
    format_type: str
    engagement_history: Dict[str, float]
    quality_metrics: Dict[str, float]
    prerequisites: List[str]
    learning_objectives: List[str]


@dataclass
class UserFeatures:
    """Features for user modeling"""
    interest_embedding: np.ndarray
    skill_vector: np.ndarray
    learning_style_vector: np.ndarray
    interaction_history: Dict[str, Any]
    knowledge_state: Dict[str, float]
    temporal_patterns: Dict[str, Any]
    contextual_factors: Dict[str, Any]


class RecommendationConfig(BaseModel):
    """Configuration for recommendation generation"""
    method: RecommendationMethod = RecommendationMethod.HYBRID
    num_recommendations: int = Field(ge=1, le=50, default=10)
    diversity_weight: float = Field(ge=0.0, le=1.0, default=0.2)
    novelty_weight: float = Field(ge=0.0, le=1.0, default=0.15)
    exploration_rate: float = Field(ge=0.0, le=1.0, default=0.1)
    recency_decay: float = Field(ge=0.0, le=1.0, default=0.7)
    cold_start_strategy: str = "content_based"
    
    class Config:
        arbitrary_types_allowed = True


class RecommendationResult(BaseModel):
    """Result of recommendation generation"""
    request_id: str
    recommendations: List[Dict[str, Any]]
    metrics: RecommendationMetrics
    explanation: Dict[str, Any]
    alternatives: List[List[Dict[str, Any]]]
    confidence_intervals: Dict[str, Tuple[float, float]]
    
    class Config:
        arbitrary_types_allowed = True


class RecommendationAgent(BaseAgent):
    """
    Advanced AI-powered recommendation agent with multi-method optimization
    
    Features:
    - Hybrid recommendation (content-based + collaborative + knowledge-based)
    - Multi-armed bandit for exploration-exploitation tradeoff
    - Advanced diversity and serendipity mechanisms
    - Context-aware recommendations
    - Real-time personalization
    - Cold-start handling
    - A/B testing framework
    """
    
    def __init__(self):
        super().__init__(
            name=settings.RECOMMENDATION_AGENT_NAME,
            role="Intelligent Content Recommendation & Personalization",
            capabilities=[
                "hybrid_recommendation",
                "multi_armed_bandit",
                "context_aware_recommendation",
                "diversity_optimization",
                "real_time_personalization",
                "cold_start_handling",
                "recommendation_explanation",
                "a_b_testing",
                "performance_monitoring"
            ]
        )
        
        self.rec_logger = setup_logger("RecommendationAgent")
        
        # Recommendation models and data
        self.user_item_matrix = sparse.lil_matrix((1000, 1000))  # Sparse matrix for scalability
        self.content_features = {}
        self.user_features = {}
        
        # Models
        self.collaborative_model = self._initialize_collaborative_model()
        self.content_model = self._initialize_content_model()
        self.bandit_model = self._initialize_bandit_model()
        
        # Performance tracking
        self.recommendation_history = []
        self.metrics_history = defaultdict(list)
        self.ab_tests = {}
        
        # Cache for performance
        self.recommendation_cache = {}
        self.similarity_cache = {}
        
        # Register message handlers
        self.register_handler(MessageType.REQUEST, self._handle_recommendation_request)
        
        self.rec_logger.info("🎯 Advanced Recommendation Agent initialized")
    
    async def act(self, message: AgentMessage) -> AgentMessage:
        """
        Main action method with advanced recommendation capabilities
        
        Supported actions:
        - 'recommend_content': Generate personalized recommendations
        - 'explain_recommendation': Explain why items were recommended
        - 'get_similar_items': Find similar content
        - 'get_user_recommendation_profile': Get user's recommendation profile
        - 'evaluate_recommendation': Evaluate recommendation quality
        - 'update_recommendation_model': Update models with feedback
        - 'a_b_test_recommendation': Run A/B test
        - 'batch_recommend': Batch recommendations
        - 'optimize_recommendation': Optimize recommendation parameters
        - 'get_recommendation_insights': Get insights from recommendation history
        """
        try:
            self.status = "processing"
            action = message.content.get('action')
            
            self.rec_logger.info(f"🎯 Processing recommendation action: {action}")
            
            # Enhanced routing with validation
            action_handlers = {
                'recommend_content': self.recommend_advanced_content,
                'explain_recommendation': self.explain_recommendation,
                'get_similar_items': self.find_similar_items,
                'get_user_recommendation_profile': self.get_user_recommendation_profile,
                'evaluate_recommendation': self.evaluate_recommendation_quality,
                'update_recommendation_model': self.update_recommendation_model,
                'a_b_test_recommendation': self.run_ab_test,
                'batch_recommend': self.batch_recommend,
                'optimize_recommendation': self.optimize_recommendation_parameters,
                'get_recommendation_insights': self.get_recommendation_insights,
                'cold_start_recommendation': self.handle_cold_start,
                'contextual_recommendation': self.contextual_recommendation
            }
            
            if action in action_handlers:
                result = await action_handlers[action](**message.content)
            else:
                result = {
                    "status": "error",
                    "message": f"Unknown action: {action}",
                    "available_actions": list(action_handlers.keys()),
                    "timestamp": datetime.now().isoformat()
                }
            
            # Create enhanced response
            response = AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content=result,
                message_type=MessageType.RESPONSE,
                timestamp=datetime.now(),
                priority=3 if "error" in result else 1
            )
            
            # Update metrics
            if "error" not in result and "recommendations" in result:
                self.recommendation_history.append({
                    "timestamp": datetime.now(),
                    "user_id": message.content.get('user_id'),
                    "num_recommendations": len(result.get('recommendations', [])),
                    "method": result.get('method', 'unknown')
                })
            
            self.rec_logger.info(f"✅ Action '{action}' completed")
            self.status = "idle"
            
            return response
            
        except Exception as e:
            self.rec_logger.error(f"❌ Error in recommendation: {str(e)}")
            self.status = "error"
            
            return AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content={
                    "status": "error",
                    "error": str(e),
                    "action": message.content.get('action'),
                    "timestamp": datetime.now().isoformat()
                },
                message_type=MessageType.ERROR,
                priority=5
            )
    
    async def recommend_advanced_content(
        self,
        user_profile: Dict[str, Any],
        available_content: List[Dict[str, Any]],
        recommendation_config: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
        request_history: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Generate advanced personalized recommendations
        
        Args:
            user_profile: Comprehensive user profile
            available_content: Available content with metadata
            recommendation_config: Configuration for recommendation
            context: Current context (device, time, location, etc.)
            request_history: History of previous requests
        
        Returns:
            Personalized recommendations with metrics and explanations
        """
        import time
        start_time = time.time()
        
        self.rec_logger.info(f"🎯 Generating recommendations for user: {user_profile.get('user_id')}")
        
        # Parse configuration
        config = self._parse_recommendation_config(
            recommendation_config, 
            user_profile
        )
        
        # Extract features
        user_features = self._extract_user_features(user_profile, context)
        content_features_list = self._extract_content_features(available_content)
        
        # Generate candidate scores using multiple methods
        candidate_scores = await self._generate_candidate_scores(
            user_features=user_features,
            content_features=content_features_list,
            method=config.method,
            context=context,
            request_history=request_history
        )
        
        # Apply diversification and novelty
        diversified_scores = self._apply_diversification(
            candidate_scores,
            user_features,
            content_features_list,
            config.diversity_weight,
            config.novelty_weight
        )
        
        # Apply multi-armed bandit for exploration-exploitation
        final_scores = self._apply_multi_armed_bandit(
            diversified_scores,
            user_profile.get('user_id'),
            config.exploration_rate
        )
        
        # Select top-k recommendations
        selected_indices = self._select_top_k_recommendations(
            final_scores,
            config.num_recommendations,
            user_features,
            content_features_list
        )
        
        # Generate alternative recommendations
        alternative_selections = self._generate_alternative_recommendations(
            candidate_scores,
            selected_indices,
            num_alternatives=3
        )
        
        # Build recommendation objects
        recommendations = self._build_recommendation_objects(
            available_content,
            selected_indices,
            final_scores,
            user_profile,
            content_features_list
        )
        
        # Calculate metrics
        metrics = self._calculate_recommendation_metrics(
            recommendations,
            user_profile,
            available_content,
            selected_indices
        )
        
        # Generate explanations
        explanations = self._generate_recommendation_explanations(
            recommendations,
            user_profile,
            content_features_list,
            selected_indices
        )
        
        # Generate confidence intervals
        confidence_intervals = self._calculate_confidence_intervals(
            recommendations,
            user_profile
        )
        
        # Create result
        request_id = f"rec_{datetime.now().timestamp()}"
        result = RecommendationResult(
            request_id=request_id,
            recommendations=recommendations,
            metrics=metrics,
            explanation=explanations,
            alternatives=alternative_selections,
            confidence_intervals=confidence_intervals
        )
        
        # Update models with this request
        await self._update_models_with_request(
            user_profile,
            selected_indices,
            recommendations,
            context
        )
        
        # Save to memory
        self.save_to_memory(f"recommendation_{request_id}", {
            "result": result.dict(),
            "user_profile": user_profile,
            "config": config.dict(),
            "context": context,
            "generated_at": datetime.now()
        })
        
        # Update performance tracking
        execution_time = time.time() - start_time
        self.metrics_history['execution_time'].append(execution_time)
        
        self.rec_logger.info(
            f"✅ Generated {len(recommendations)} recommendations in {execution_time:.2f}s "
            f"(method: {config.method}, diversity: {config.diversity_weight})"
        )
        
        return {
            "status": "success",
            "request_id": request_id,
            "result": result.dict(),
            "performance": {
                "execution_time": execution_time,
                "method": config.method.value,
                "num_candidates": len(available_content),
                "cache_hit": request_id in self.recommendation_cache
            }
        }
    
    async def explain_recommendation(
        self,
        recommendation: Dict[str, Any],
        user_profile: Dict[str, Any],
        explanation_type: str = "detailed"
    ) -> Dict[str, Any]:
        """
        Explain why a specific item was recommended
        
        Args:
            recommendation: The recommendation to explain
            user_profile: User profile for context
            explanation_type: Type of explanation (simple, detailed, visual, counterfactual)
        
        Returns:
            Comprehensive explanation
        """
        self.rec_logger.info(f"💡 Generating {explanation_type} explanation for recommendation")
        
        # Extract features for explanation
        user_features = self._extract_user_features(user_profile)
        content_features = self._extract_content_features([recommendation])[0]
        
        # Generate explanation based on type
        explanation_generators = {
            "simple": self._generate_simple_explanation,
            "detailed": self._generate_detailed_explanation,
            "visual": self._generate_visual_explanation,
            "counterfactual": self._generate_counterfactual_explanation,
            "comparative": self._generate_comparative_explanation
        }
        
        generator = explanation_generators.get(
            explanation_type, 
            self._generate_detailed_explanation
        )
        
        explanation = generator(recommendation, user_features, content_features)
        
        # Calculate explanation metrics
        explanation_metrics = self._calculate_explanation_metrics(explanation)
        
        return {
            "status": "success",
            "recommendation_id": recommendation.get('content_id'),
            "explanation_type": explanation_type,
            "explanation": explanation,
            "metrics": explanation_metrics,
            "trust_score": self._calculate_explanation_trust_score(explanation, user_profile)
        }
    
    async def find_similar_items(
        self,
        target_content: Dict[str, Any],
        candidate_content: List[Dict[str, Any]],
        similarity_metric: str = "cosine",
        max_items: int = 10,
        diversity_weight: float = 0.3
    ) -> Dict[str, Any]:
        """
        Find items similar to target content with diversity
        
        Args:
            target_content: Target content to find similar items for
            candidate_content: Candidate items
            similarity_metric: Metric for similarity calculation
            max_items: Maximum number of similar items to return
            diversity_weight: Weight for diversity in ranking
        
        Returns:
            Similar items with similarity scores
        """
        self.rec_logger.info(f"🔍 Finding items similar to: {target_content.get('title')}")
        
        # Extract features
        target_features = self._extract_content_features([target_content])[0]
        candidate_features = self._extract_content_features(candidate_content)
        
        # Calculate similarities
        similarities = self._calculate_content_similarities(
            target_features,
            candidate_features,
            similarity_metric
        )
        
        # Apply diversity
        diversified_similarities = self._apply_diversity_to_similarities(
            similarities,
            candidate_features,
            diversity_weight
        )
        
        # Select top items
        top_indices = np.argsort(diversified_similarities)[-max_items:][::-1]
        
        # Build results
        similar_items = []
        for idx in top_indices:
            similarity_score = float(diversified_similarities[idx])
            if similarity_score > 0:  # Only include positive similarities
                item = candidate_content[idx]
                similar_items.append({
                    "content_id": item.get('id'),
                    "title": item.get('title'),
                    "similarity_score": similarity_score,
                    "similarity_reasons": self._generate_similarity_reasons(
                        target_features,
                        candidate_features[idx]
                    )
                })
        
        return {
            "status": "success",
            "target_content": target_content.get('title'),
            "similar_items": similar_items,
            "similarity_distribution": {
                "min": float(np.min(diversified_similarities)),
                "max": float(np.max(diversified_similarities)),
                "mean": float(np.mean(diversified_similarities)),
                "std": float(np.std(diversified_similarities))
            }
        }
    
    async def get_user_recommendation_profile(
        self,
        user_profile: Dict[str, Any],
        history_window_days: int = 30
    ) -> Dict[str, Any]:
        """
        Generate comprehensive recommendation profile for user
        
        Args:
            user_profile: User profile
            history_window_days: Window for analyzing history
        
        Returns:
            User's recommendation profile
        """
        self.rec_logger.info(f"📊 Generating recommendation profile for user: {user_profile.get('user_id')}")
        
        # Extract features
        user_features = self._extract_user_features(user_profile)
        
        # Analyze recommendation patterns
        user_history = self._get_user_recommendation_history(
            user_profile.get('user_id'),
            history_window_days
        )
        
        # Generate profile
        profile = {
            "user_id": user_profile.get('user_id'),
            "generated_at": datetime.now().isoformat(),
            "feature_analysis": self._analyze_user_features(user_features),
            "preference_patterns": self._extract_preference_patterns(user_history),
            "diversity_profile": self._calculate_user_diversity_profile(user_history),
            "novelty_seeking": self._calculate_novelty_seeking(user_history),
            "engagement_patterns": self._analyze_engagement_patterns(user_history),
            "recommendation_responsiveness": self._calculate_responsiveness(user_history),
            "optimal_recommendation_params": self._optimize_parameters_for_user(user_features, user_history)
        }
        
        return {
            "status": "success",
            "profile": profile,
            "insights": self._generate_profile_insights(profile),
            "recommendations": self._generate_profile_recommendations(profile)
        }
    
    async def evaluate_recommendation_quality(
        self,
        recommendations: List[Dict[str, Any]],
        ground_truth: Dict[str, Any],
        evaluation_metrics: List[RecommendationMetric]
    ) -> Dict[str, Any]:
        """
        Evaluate recommendation quality with multiple metrics
        
        Args:
            recommendations: Generated recommendations
            ground_truth: Ground truth data (clicks, ratings, etc.)
            evaluation_metrics: Metrics to calculate
        
        Returns:
            Comprehensive evaluation results
        """
        self.rec_logger.info(f"📈 Evaluating {len(recommendations)} recommendations")
        
        evaluation_results = {}
        
        # Calculate each requested metric
        metric_calculators = {
            RecommendationMetric.NDCG: self._calculate_ndcg,
            RecommendationMetric.PRECISION: self._calculate_precision,
            RecommendationMetric.RECALL: self._calculate_recall,
            RecommendationMetric.MRR: self._calculate_mrr,
            RecommendationMetric.COVERAGE: self._calculate_coverage,
            RecommendationMetric.DIVERSITY: self._calculate_diversity,
            RecommendationMetric.NOVELTY: self._calculate_novelty,
            RecommendationMetric.SERENDIPITY: self._calculate_serendipity
        }
        
        for metric in evaluation_metrics:
            if metric in metric_calculators:
                evaluation_results[metric.value] = metric_calculators[metric](
                    recommendations, ground_truth
                )
        
        # Calculate overall score
        overall_score = self._calculate_overall_evaluation_score(evaluation_results)
        
        # Generate evaluation report
        evaluation_report = self._generate_evaluation_report(evaluation_results, recommendations)
        
        return {
            "status": "success",
            "evaluation_results": evaluation_results,
            "overall_score": overall_score,
            "evaluation_report": evaluation_report,
            "strengths": self._identify_strengths(evaluation_results),
            "improvement_areas": self._identify_improvement_areas(evaluation_results)
        }
    
    async def update_recommendation_model(
        self,
        feedback_data: List[Dict[str, Any]],
        update_type: str = "incremental"
    ) -> Dict[str, Any]:
        """
        Update recommendation models with new feedback
        
        Args:
            feedback_data: New feedback data
            update_type: Type of update (incremental, full, online)
        
        Returns:
            Update results with metrics
        """
        self.rec_logger.info(f"🔄 Updating recommendation model with {len(feedback_data)} feedback items")
        
        # Process feedback
        processed_feedback = self._process_feedback_data(feedback_data)
        
        # Update models based on type
        update_results = {}
        
        if update_type == "incremental":
            update_results = await self._incremental_update(processed_feedback)
        elif update_type == "full":
            update_results = await self._full_model_update(processed_feedback)
        elif update_type == "online":
            update_results = await self._online_update(processed_feedback)
        
        # Calculate update impact
        update_impact = self._calculate_update_impact(update_results, processed_feedback)
        
        return {
            "status": "success",
            "update_type": update_type,
            "update_results": update_results,
            "update_impact": update_impact,
            "models_updated": list(update_results.keys()),
            "next_update_recommendation": self._recommend_next_update(update_impact)
        }
    
    async def run_ab_test(
        self,
        test_config: Dict[str, Any],
        user_segment: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Run A/B test for recommendation algorithms
        
        Args:
            test_config: A/B test configuration
            user_segment: User segment to test on
        
        Returns:
            A/B test results
        """
        self.rec_logger.info(f"🔬 Running A/B test: {test_config.get('test_name')}")
        
        # Validate test config
        validated_config = self._validate_ab_test_config(test_config)
        
        # Assign users to groups
        user_groups = self._assign_users_to_groups(
            validated_config['group_sizes'],
            user_segment
        )
        
        # Run test for each group
        test_results = {}
        for group_name, user_ids in user_groups.items():
            group_config = validated_config['variations'][group_name]
            
            # Generate recommendations for group
            group_results = await self._run_test_for_group(
                user_ids,
                group_config,
                validated_config['duration_days']
            )
            
            test_results[group_name] = group_results
        
        # Analyze results
        analysis_results = self._analyze_ab_test_results(test_results, validated_config)
        
        # Determine winner
        winner = self._determine_ab_test_winner(analysis_results, validated_config)
        
        # Store test for future reference
        test_id = f"ab_test_{datetime.now().timestamp()}"
        self.ab_tests[test_id] = {
            "config": validated_config,
            "results": test_results,
            "analysis": analysis_results,
            "winner": winner,
            "completed_at": datetime.now()
        }
        
        return {
            "status": "success",
            "test_id": test_id,
            "test_name": validated_config['test_name'],
            "results": test_results,
            "analysis": analysis_results,
            "winner": winner,
            "recommendation": self._generate_ab_test_recommendation(analysis_results, winner)
        }
    
    async def batch_recommend(
        self,
        user_profiles: List[Dict[str, Any]],
        available_content: List[Dict[str, Any]],
        batch_size: int = 10
    ) -> Dict[str, Any]:
        """
        Generate recommendations for multiple users in batch
        
        Args:
            user_profiles: List of user profiles
            available_content: Available content
            batch_size: Batch size for processing
        
        Returns:
            Batch recommendations
        """
        self.rec_logger.info(f"⚡ Batch recommending for {len(user_profiles)} users")
        
        results = []
        for i in range(0, len(user_profiles), batch_size):
            batch = user_profiles[i:i + batch_size]
            
            # Process batch in parallel
            batch_tasks = [
                self.recommend_advanced_content(
                    user_profile=profile,
                    available_content=available_content,
                    recommendation_config={"num_recommendations": 5}
                )
                for profile in batch
            ]
            
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            
            for profile, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    results.append({
                        "user_id": profile.get('user_id'),
                        "status": "error",
                        "error": str(result)
                    })
                else:
                    results.append({
                        "user_id": profile.get('user_id'),
                        "status": "success",
                        "result": result
                    })
        
        # Batch statistics
        successful = sum(1 for r in results if r["status"] == "success")
        
        return {
            "status": "success",
            "batch_id": f"batch_{datetime.now().timestamp()}",
            "results": results,
            "statistics": {
                "total": len(results),
                "successful": successful,
                "failed": len(results) - successful,
                "success_rate": successful / len(results) if results else 0,
                "avg_recommendations_per_user": np.mean([
                    len(r.get('result', {}).get('result', {}).get('recommendations', []))
                    for r in results if r["status"] == "success"
                ]) if successful > 0 else 0
            }
        }
    
    async def optimize_recommendation_parameters(
        self,
        optimization_goal: str = "engagement",
        user_segment: Optional[Dict[str, Any]] = None,
        optimization_method: str = "bayesian"
    ) -> Dict[str, Any]:
        """
        Optimize recommendation parameters
        
        Args:
            optimization_goal: Goal to optimize for
            user_segment: User segment to optimize for
            optimization_method: Optimization method
        
        Returns:
            Optimized parameters
        """
        self.rec_logger.info(f"⚙️ Optimizing parameters for goal: {optimization_goal}")
        
        # Define parameter space
        parameter_space = self._define_parameter_space(optimization_goal)
        
        # Run optimization
        optimization_results = await self._run_parameter_optimization(
            parameter_space,
            optimization_goal,
            user_segment,
            optimization_method
        )
        
        # Extract optimal parameters
        optimal_parameters = self._extract_optimal_parameters(optimization_results)
        
        # Validate optimal parameters
        validation_results = await self._validate_optimal_parameters(
            optimal_parameters,
            optimization_goal,
            user_segment
        )
        
        return {
            "status": "success",
            "optimization_goal": optimization_goal,
            "optimal_parameters": optimal_parameters,
            "optimization_results": optimization_results,
            "validation_results": validation_results,
            "improvement_estimate": self._estimate_improvement(
                optimal_parameters,
                optimization_results
            )
        }
    
    async def get_recommendation_insights(
        self,
        time_window_days: int = 7,
        insight_type: str = "all"
    ) -> Dict[str, Any]:
        """
        Get insights from recommendation history
        
        Args:
            time_window_days: Time window for analysis
            insight_type: Type of insights to generate
        
        Returns:
            Recommendation insights
        """
        self.rec_logger.info(f"📊 Generating recommendation insights for last {time_window_days} days")
        
        # Filter recent history
        cutoff_date = datetime.now() - timedelta(days=time_window_days)
        recent_history = [
            rec for rec in self.recommendation_history
            if rec["timestamp"] > cutoff_date
        ]
        
        if not recent_history:
            return {
                "status": "success",
                "message": f"No recommendations found in last {time_window_days} days",
                "time_window_days": time_window_days
            }
        
        # Generate insights based on type
        insight_generators = {
            "performance": self._generate_performance_insights,
            "user_behavior": self._generate_user_behavior_insights,
            "content_popularity": self._generate_content_popularity_insights,
            "algorithm_performance": self._generate_algorithm_performance_insights,
            "all": self._generate_all_insights
        }
        
        generator = insight_generators.get(insight_type, self._generate_all_insights)
        insights = generator(recent_history, time_window_days)
        
        return {
            "status": "success",
            "insights": insights,
            "summary": {
                "time_window_days": time_window_days,
                "total_recommendations": len(recent_history),
                "unique_users": len(set(rec["user_id"] for rec in recent_history if "user_id" in rec)),
                "insight_types_generated": list(insights.keys())
            }
        }
    
    async def handle_cold_start(
        self,
        new_user_profile: Dict[str, Any],
        available_content: List[Dict[str, Any]],
        cold_start_strategy: str = "hybrid"
    ) -> Dict[str, Any]:
        """
        Handle cold-start problem for new users/items
        
        Args:
            new_user_profile: Profile of new user
            available_content: Available content
            cold_start_strategy: Strategy for cold start
        
        Returns:
            Cold-start recommendations
        """
        self.rec_logger.info(f"❄️ Handling cold start for new user: {new_user_profile.get('user_id')}")
        
        cold_start_strategies = {
            "popularity_based": self._popularity_based_cold_start,
            "content_based": self._content_based_cold_start,
            "demographic_based": self._demographic_based_cold_start,
            "hybrid": self._hybrid_cold_start,
            "explorative": self._explorative_cold_start
        }
        
        strategy = cold_start_strategies.get(cold_start_strategy, self._hybrid_cold_start)
        
        recommendations = await strategy(new_user_profile, available_content)
        
        return {
            "status": "success",
            "cold_start_strategy": cold_start_strategy,
            "is_cold_start": True,
            "recommendations": recommendations,
            "confidence_level": "low",  # Lower confidence for cold start
            "explanation": "These recommendations are based on general patterns due to limited user history."
        }
    
    async def contextual_recommendation(
        self,
        user_profile: Dict[str, Any],
        available_content: List[Dict[str, Any]],
        context: Dict[str, Any],
        context_weight: float = 0.3
    ) -> Dict[str, Any]:
        """
        Generate context-aware recommendations
        
        Args:
            user_profile: User profile
            available_content: Available content
            context: Context information (time, location, device, mood, etc.)
            context_weight: Weight for context in recommendations
        
        Returns:
            Context-aware recommendations
        """
        self.rec_logger.info(f"🌍 Generating context-aware recommendations")
        
        # Extract context features
        context_features = self._extract_context_features(context)
        
        # Generate base recommendations
        base_recommendations = await self.recommend_advanced_content(
            user_profile=user_profile,
            available_content=available_content,
            context=context
        )
        
        # Adjust for context
        context_adjusted = self._adjust_for_context(
            base_recommendations,
            context_features,
            context_weight
        )
        
        return {
            "status": "success",
            "context_used": list(context.keys()),
            "context_weight": context_weight,
            "base_recommendations": base_recommendations.get('result', {}),
            "context_adjusted_recommendations": context_adjusted,
            "context_impact": self._calculate_context_impact(
                base_recommendations,
                context_adjusted
            )
        }
    
    # ========== PRIVATE HELPER METHODS ==========
    
    def _initialize_collaborative_model(self):
        """Initialize collaborative filtering model"""
        # Placeholder - in real implementation, initialize matrix factorization, etc.
        return {
            "type": "matrix_factorization",
            "latent_factors": 10,
            "initialized": True
        }
    
    def _initialize_content_model(self):
        """Initialize content-based recommendation model"""
        return {
            "type": "embedding_based",
            "embedding_dim": 768,
            "similarity_metric": "cosine"
        }
    
    def _initialize_bandit_model(self):
        """Initialize multi-armed bandit model"""
        return {
            "type": "thompson_sampling",
            "arms": {},  # content items as arms
            "initialized": True
        }
    
    def _parse_recommendation_config(self, config_dict: Optional[Dict], 
                                   user_profile: Dict) -> RecommendationConfig:
        """Parse recommendation configuration"""
        if not config_dict:
            # Use default config with user-specific adjustments
            default_config = RecommendationConfig()
            
            # Adjust based on user profile
            if user_profile.get('experience_level') == 'beginner':
                default_config.exploration_rate = 0.2
                default_config.diversity_weight = 0.3
            elif user_profile.get('experience_level') == 'expert':
                default_config.exploration_rate = 0.05
                default_config.diversity_weight = 0.1
            
            return default_config
        
        return RecommendationConfig(**config_dict)
    
    def _extract_user_features(self, user_profile: Dict, 
                             context: Optional[Dict] = None) -> UserFeatures:
        """Extract features from user profile"""
        # Extract interests embedding
        interests = user_profile.get('interests', [])
        interest_text = " ".join(interests) if interests else "general learning"
        interest_embedding = embedding_manager.encode_single(interest_text)
        
        # Extract skill vector
        skill_mapping = {'beginner': 0.2, 'intermediate': 0.5, 'advanced': 0.8, 'expert': 1.0}
        skill_level = skill_mapping.get(user_profile.get('skill_level', 'intermediate'), 0.5)
        skill_vector = np.array([skill_level])
        
        # Extract learning style vector
        style_mapping = {'visual': [1,0,0,0], 'auditory': [0,1,0,0], 
                        'kinesthetic': [0,0,1,0], 'reading': [0,0,0,1]}
        learning_style = style_mapping.get(
            user_profile.get('learning_style', 'visual'),
            [0.25, 0.25, 0.25, 0.25]
        )
        learning_style_vector = np.array(learning_style)
        
        # Combine with context if available
        temporal_factors = {}
        if context and 'timestamp' in context:
            hour = datetime.fromisoformat(context['timestamp']).hour
            temporal_factors = {
                'hour_of_day': hour,
                'is_weekend': datetime.fromisoformat(context['timestamp']).weekday() >= 5
            }
        
        return UserFeatures(
            interest_embedding=interest_embedding,
            skill_vector=skill_vector,
            learning_style_vector=learning_style_vector,
            interaction_history=user_profile.get('interaction_history', {}),
            knowledge_state=user_profile.get('knowledge_state', {}),
            temporal_patterns=temporal_factors,
            contextual_factors=context or {}
        )
    
    def _extract_content_features(self, content_list: List[Dict]) -> List[ContentFeatures]:
        """Extract features from content"""
        features_list = []
        
        for content in content_list:
            # Extract topic embedding
            topic_text = content.get('title', '') + " " + " ".join(content.get('topics', []))
            topic_embedding = embedding_manager.encode_single(topic_text)
            
            # Extract difficulty
            difficulty_mapping = {'beginner': 0.2, 'intermediate': 0.5, 
                                'advanced': 0.8, 'expert': 1.0}
            difficulty_level = difficulty_mapping.get(
                content.get('difficulty', 'intermediate'), 0.5
            )
            
            features = ContentFeatures(
                topic_embedding=topic_embedding,
                difficulty_level=difficulty_level,
                estimated_duration=content.get('estimated_duration', 30),
                content_type=content.get('type', 'unknown'),
                format_type=content.get('format', 'mixed'),
                engagement_history=content.get('engagement_metrics', {}),
                quality_metrics=content.get('quality_metrics', {}),
                prerequisites=content.get('prerequisites', []),
                learning_objectives=content.get('learning_objectives', [])
            )
            
            features_list.append(features)
        
        return features_list
    
    async def _generate_candidate_scores(
        self,
        user_features: UserFeatures,
        content_features: List[ContentFeatures],
        method: RecommendationMethod,
        context: Optional[Dict],
        request_history: Optional[List[Dict]]
    ) -> np.ndarray:
        """Generate scores using multiple methods"""
        
        if method == RecommendationMethod.CONTENT_BASED:
            scores = self._content_based_scoring(user_features, content_features)
        
        elif method == RecommendationMethod.COLLABORATIVE_FILTERING:
            scores = await self._collaborative_scoring(user_features, content_features)
        
        elif method == RecommendationMethod.HYBRID:
            # Combine multiple methods
            content_scores = self._content_based_scoring(user_features, content_features)
            collab_scores = await self._collaborative_scoring(user_features, content_features)
            
            # Weighted combination (adjust weights based on context)
            weights = self._determine_hybrid_weights(user_features, context)
            scores = (weights['content'] * content_scores + 
                     weights['collaborative'] * collab_scores)
        
        elif method == RecommendationMethod.KNOWLEDGE_BASED:
            scores = self._knowledge_based_scoring(user_features, content_features)
        
        else:
            # Default to content-based
            scores = self._content_based_scoring(user_features, content_features)
        
        # Apply recency decay if there's history
        if request_history:
            scores = self._apply_recency_decay(scores, request_history)
        
        return scores
    
    def _content_based_scoring(
        self,
        user_features: UserFeatures,
        content_features: List[ContentFeatures]
    ) -> np.ndarray:
        """Advanced content-based scoring"""
        scores = np.zeros(len(content_features))
        
        for i, content in enumerate(content_features):
            # 1. Topic similarity (40%)
            topic_similarity = 1 - cosine(
                user_features.interest_embedding,
                content.topic_embedding
            )
            topic_similarity = max(0, topic_similarity)  # Ensure non-negative
            scores[i] += 0.4 * topic_similarity
            
            # 2. Difficulty match (25%)
            skill_level = user_features.skill_vector[0]
            difficulty_diff = abs(skill_level - content.difficulty_level)
            difficulty_match = max(0, 1 - difficulty_diff * 2)  # Strong penalty for mismatch
            scores[i] += 0.25 * difficulty_match
            
            # 3. Format compatibility (15%)
            format_compatibility = self._calculate_format_compatibility(
                user_features.learning_style_vector,
                content.format_type
            )
            scores[i] += 0.15 * format_compatibility
            
            # 4. Knowledge progression (10%)
            knowledge_progression = self._calculate_knowledge_progression(
                user_features.knowledge_state,
                content.prerequisites
            )
            scores[i] += 0.1 * knowledge_progression
            
            # 5. Quality/engagement (10%)
            quality_score = content.quality_metrics.get('overall_score', 0.5)
            scores[i] += 0.1 * quality_score
        
        return scores
    
    async def _collaborative_scoring(
        self,
        user_features: UserFeatures,
        content_features: List[ContentFeatures]
    ) -> np.ndarray:
        """Advanced collaborative filtering scoring"""
        # In real implementation, this would use matrix factorization, etc.
        # For now, return baseline scores with some noise
        baseline = np.random.uniform(0.3, 0.7, len(content_features))
        
        # Add some user-specific variation
        user_id_hash = hash(str(user_features.interest_embedding.tobytes())) % 100
        np.random.seed(user_id_hash)
        user_variation = np.random.uniform(-0.2, 0.2, len(content_features))
        
        scores = np.clip(baseline + user_variation, 0, 1)
        return scores
    
    def _knowledge_based_scoring(
        self,
        user_features: UserFeatures,
        content_features: List[ContentFeatures]
    ) -> np.ndarray:
        """Knowledge-based scoring based on learning objectives"""
        scores = np.zeros(len(content_features))
        
        for i, content in enumerate(content_features):
            # Check if content addresses knowledge gaps
            knowledge_gaps = self._identify_knowledge_gaps(
                user_features.knowledge_state,
                content.learning_objectives
            )
            
            gap_coverage = 1 - (len(knowledge_gaps) / max(1, len(content.learning_objectives)))
            scores[i] = gap_coverage
        
        return scores
    
    def _apply_diversification(
        self,
        scores: np.ndarray,
        user_features: UserFeatures,
        content_features: List[ContentFeatures],
        diversity_weight: float,
        novelty_weight: float
    ) -> np.ndarray:
        """Apply diversification and novelty to scores"""
        diversified_scores = scores.copy()
        
        if diversity_weight > 0:
            # Calculate diversity between items
            diversity_boost = self._calculate_diversity_boost(
                content_features,
                diversity_weight
            )
            diversified_scores += diversity_boost
        
        if novelty_weight > 0:
            # Calculate novelty for user
            novelty_boost = self._calculate_novelty_boost(
                user_features,
                content_features,
                novelty_weight
            )
            diversified_scores += novelty_boost
        
        # Normalize back to reasonable range
        diversified_scores = np.clip(diversified_scores, 0, 1)
        
        return diversified_scores
    
    def _apply_multi_armed_bandit(
        self,
        scores: np.ndarray,
        user_id: str,
        exploration_rate: float
    ) -> np.ndarray:
        """Apply multi-armed bandit for exploration-exploitation tradeoff"""
        bandit_scores = scores.copy()
        
        # Determine which items to explore
        exploration_mask = np.random.random(len(scores)) < exploration_rate
        
        # Boost exploration items
        exploration_boost = np.random.uniform(0.1, 0.3, len(scores))
        bandit_scores[exploration_mask] += exploration_boost[exploration_mask]
        
        # Clip and return
        bandit_scores = np.clip(bandit_scores, 0, 1)
        
        # Update bandit model
        self._update_bandit_model(user_id, exploration_mask, scores)
        
        return bandit_scores
    
    def _select_top_k_recommendations(
        self,
        scores: np.ndarray,
        k: int,
        user_features: UserFeatures,
        content_features: List[ContentFeatures]
    ) -> List[int]:
        """Select top-k recommendations with constraints"""
        # Get top candidates
        candidate_indices = np.argsort(scores)[-k*2:][::-1]  # Get 2k candidates
        
        # Apply constraints
        filtered_indices = []
        for idx in candidate_indices:
            if self._satisfies_constraints(idx, user_features, content_features):
                filtered_indices.append(idx)
            if len(filtered_indices) >= k:
                break
        
        # If not enough items, relax constraints
        if len(filtered_indices) < k:
            filtered_indices = list(candidate_indices)[:k]
        
        return filtered_indices
    
    def _build_recommendation_objects(
        self,
        available_content: List[Dict],
        selected_indices: List[int],
        scores: np.ndarray,
        user_profile: Dict,
        content_features: List[ContentFeatures]
    ) -> List[Dict]:
        """Build recommendation objects with metadata"""
        recommendations = []
        
        for rank, idx in enumerate(selected_indices, 1):
            content = available_content[idx]
            features = content_features[idx]
            score = scores[idx]
            
            recommendation = {
                "recommendation_id": f"rec_{datetime.now().timestamp()}_{idx}",
                "content_id": content.get('id'),
                "title": content.get('title'),
                "rank": rank,
                "relevance_score": float(score),
                "score_components": self._calculate_score_components(
                    user_profile,
                    features,
                    score
                ),
                "reasoning_components": self._extract_reasoning_components(
                    user_profile,
                    features
                ),
                "metadata": {
                    "type": content.get('type'),
                    "estimated_duration": content.get('estimated_duration', 30),
                    "difficulty": content.get('difficulty', 'intermediate'),
                    "format": content.get('format', 'mixed')
                },
                "confidence": self._calculate_recommendation_confidence(
                    user_profile,
                    features,
                    score
                )
            }
            
            recommendations.append(recommendation)
        
        return recommendations
    
    def _calculate_recommendation_metrics(
        self,
        recommendations: List[Dict],
        user_profile: Dict,
        available_content: List[Dict],
        selected_indices: List[int]
    ) -> RecommendationMetrics:
        """Calculate comprehensive recommendation metrics"""
        
        # Calculate relevance (average score)
        relevance_scores = [r['relevance_score'] for r in recommendations]
        relevance_score = np.mean(relevance_scores) if relevance_scores else 0
        
        # Calculate personalization
        personalization_score = self._calculate_personalization_score(
            user_profile,
            recommendations
        )
        
        # Calculate diversity
        diversity_score = self._calculate_recommendation_diversity(
            recommendations,
            available_content,
            selected_indices
        )
        
        # Calculate novelty
        novelty_score = self._calculate_recommendation_novelty(
            user_profile,
            recommendations
        )
        
        # Calculate coverage
        coverage_score = self._calculate_coverage_score(
            selected_indices,
            len(available_content)
        )
        
        # Calculate confidence
        confidence_score = np.mean([r.get('confidence', 0.5) for r in recommendations])
        
        # Calculate actionability
        actionability_score = self._calculate_actionability_score(
            user_profile,
            recommendations
        )
        
        return RecommendationMetrics(
            relevance_score=float(relevance_score),
            personalization_score=float(personalization_score),
            diversity_score=float(diversity_score),
            novelty_score=float(novelty_score),
            coverage_score=float(coverage_score),
            confidence_score=float(confidence_score),
            actionability_score=float(actionability_score)
        )
    
    # Additional helper methods would be implemented here...
    # _generate_recommendation_explanations, _calculate_confidence_intervals,
    # _generate_alternative_recommendations, etc.
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report"""
        base_report = super().get_performance_report()
        
        # Calculate recommendation metrics
        total_recommendations = len(self.recommendation_history)
        avg_execution_time = np.mean(self.metrics_history['execution_time']) if self.metrics_history['execution_time'] else 0
        
        base_report.update({
            "recommendation_metrics": {
                "total_recommendations_generated": total_recommendations,
                "avg_recommendations_per_request": np.mean([
                    rec.get('num_recommendations', 0) 
                    for rec in self.recommendation_history
                ]) if total_recommendations > 0 else 0,
                "avg_execution_time": avg_execution_time,
                "cache_hit_rate": len(self.recommendation_cache) / max(1, total_recommendations),
                "ab_tests_completed": len(self.ab_tests),
                "models": {
                    "collaborative": self.collaborative_model['type'],
                    "content": self.content_model['type'],
                    "bandit": self.bandit_model['type']
                }
            }
        })
        
        return base_report


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    """Test the recommendation agent"""
    import asyncio
    
    async def test_recommendation():
        agent = RecommendationAgent()
        
        # Test data
        user_profile = {
            "user_id": "test_user_001",
            "interests": ["machine_learning", "python", "data_science"],
            "skill_level": "intermediate",
            "learning_style": "visual",
            "knowledge_state": {
                "python_basics": 0.8,
                "machine_learning": 0.6,
                "deep_learning": 0.3
            }
        }
        
        available_content = [
            {
                "id": "ml_basics",
                "title": "Machine Learning Basics",
                "type": "course",
                "difficulty": "intermediate",
                "estimated_duration": 120,
                "topics": ["machine_learning", "python", "algorithms"],
                "format": "video_interactive",
                "prerequisites": ["python_basics"]
            },
            {
                "id": "deep_learning",
                "title": "Deep Learning Fundamentals",
                "type": "course",
                "difficulty": "advanced",
                "estimated_duration": 180,
                "topics": ["deep_learning", "neural_networks", "python"],
                "format": "interactive",
                "prerequisites": ["machine_learning", "linear_algebra"]
            },
            {
                "id": "python_advanced",
                "title": "Advanced Python Programming",
                "type": "course",
                "difficulty": "advanced",
                "estimated_duration": 150,
                "topics": ["python", "programming", "software_engineering"],
                "format": "text_interactive",
                "prerequisites": ["python_basics"]
            }
        ]
        
        # Test recommendation
        message = AgentMessage(
            sender="orchestrator",
            receiver=agent.name,
            content={
                "action": "recommend_content",
                "user_profile": user_profile,
                "available_content": available_content,
                "recommendation_config": {
                    "method": "hybrid",
                    "num_recommendations": 3,
                    "diversity_weight": 0.2
                }
            },
            message_type=MessageType.REQUEST
        )
        
        response = await agent.act(message)
        print("Recommendations generated:", json.dumps(response.content, indent=2))
        
        # Get performance report
        print("\nPerformance Report:")
        print(json.dumps(agent.get_performance_report(), indent=2, default=str))
    
    # Run test
    asyncio.run(test_recommendation())