"""
Profiling Agent - Advanced Learner Profile Analysis
"""
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from datetime import datetime, timedelta
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from agents.base_agent import BaseAgent, AgentMessage, MessageType
from utils.embeddings import embedding_manager
from utils.logger import setup_logger
from config import settings
import pandas as pd
from enum import Enum
import json


class LearningStyle(str, Enum):
    """Learning styles taxonomy"""
    VISUAL = "visual"
    AUDITORY = "auditory"
    KINESTHETIC = "kinesthetic"
    READING_WRITING = "reading_writing"
    MULTIMODAL = "multimodal"


class SkillLevel(str, Enum):
    """Skill levels taxonomy"""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


class EngagementLevel(str, Enum):
    """Engagement levels"""
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class ProfilingAgent(BaseAgent):
    """
    Advanced learner profiling agent with cognitive analysis
    
    Features:
    - Deep learning style analysis (VARK model)
    - Skill level assessment with confidence scores
    - Cognitive load estimation
    - Learning pattern detection
    - Similarity-based clustering
    - Progress trajectory prediction
    """
    
    def __init__(self):
        super().__init__(
            name=settings.PROFILING_AGENT_NAME,
            role="Advanced Learner Profile Analysis & Cognitive Assessment",
            capabilities=[
                "learning_style_detection",
                "skill_assessment", 
                "engagement_analysis",
                "similarity_clustering",
                "progress_prediction",
                "cognitive_load_estimation"
            ]
        )
        
        # Initialize profiling models
        self.learning_styles = list(LearningStyle)
        self.skill_levels = list(SkillLevel)
        self.profiler_logger = setup_logger("ProfilingAgent")
        
        # Model storage
        self.clustering_model = None
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        
        # Performance tracking
        self.profiles_processed = 0
        self.clusters_created = 0
        
        # Register message handlers
        self.register_handler(MessageType.REQUEST, self._handle_request)
        
        self.profiler_logger.info("✅ Profiling Agent initialized successfully")
    
    async def act(self, message: AgentMessage) -> AgentMessage:
        """
        Main action method - enhanced with better routing
        
        Supported actions:
        - 'profile_learner': Create comprehensive learner profile
        - 'analyze_interactions': Deep analysis of learning patterns
        - 'cluster_learners': Group similar learners
        - 'get_similar_learners': Find similar learners
        - 'predict_progress': Predict learning trajectory
        - 'assess_cognitive_load': Estimate cognitive load
        """
        try:
            self.status = "processing"
            action = message.content.get('action')
            
            self.profiler_logger.info(f"📊 Processing action: {action}")
            
            # Route to appropriate handler
            if action == 'profile_learner':
                result = await self.profile_learner_advanced(
                    message.content.get('learner_data')
                )
            elif action == 'analyze_interactions':
                result = await self.analyze_learning_patterns(
                    message.content.get('interactions')
                )
            elif action == 'cluster_learners':
                result = await self.cluster_learners_advanced(
                    message.content.get('learners_data')
                )
            elif action == 'get_similar_learners':
                result = await self.find_similar_learners(
                    message.content.get('learner_id'),
                    message.content.get('top_k', 5)
                )
            elif action == 'predict_progress':
                result = await self.predict_learning_trajectory(
                    message.content.get('learner_profile'),
                    message.content.get('target_content')
                )
            elif action == 'assess_cognitive_load':
                result = await self.assess_cognitive_load(
                    message.content.get('learner_profile'),
                    message.content.get('content_difficulty')
                )
            else:
                result = {
                    "status": "error",
                    "message": f"Unknown action: {action}",
                    "available_actions": [
                        "profile_learner", "analyze_interactions", 
                        "cluster_learners", "get_similar_learners",
                        "predict_progress", "assess_cognitive_load"
                    ]
                }
            
            # Create response
            response_message = AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content=result,
                message_type=MessageType.RESPONSE,
                timestamp=datetime.now()
            )
            
            self.profiles_processed += 1
            self.status = "idle"
            
            self.profiler_logger.info(f"✅ Action {action} completed successfully")
            
            return response_message
            
        except Exception as e:
            self.profiler_logger.error(f"❌ Error in act(): {str(e)}")
            self.status = "error"
            
            return AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content={
                    "status": "error",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                message_type=MessageType.ERROR,
                priority=5
            )
    
    async def profile_learner_advanced(self, learner_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create comprehensive learner profile with cognitive analysis
        
        Args:
            learner_data: {
                'learner_id': str,
                'demographics': {...},
                'interactions': [...],
                'assessments': [...],
                'preferences': {...}
            }
        
        Returns:
            Advanced profile with cognitive metrics
        """
        self.profiler_logger.info(f"🔍 Profiling learner: {learner_data.get('learner_id')}")
        
        # 1. Extract basic information
        learner_id = learner_data.get('learner_id')
        interactions = learner_data.get('interactions', [])
        assessments = learner_data.get('assessments', [])
        preferences = learner_data.get('preferences', {})
        
        # 2. Perform multi-faceted analysis
        learning_style = self._analyze_learning_style_advanced(preferences, interactions)
        skill_level = self._assess_skill_level_advanced(assessments, interactions)
        engagement_level = self._calculate_engagement_advanced(interactions)
        interests = self._extract_interests_advanced(interactions)
        cognitive_style = self._analyze_cognitive_style(interactions)
        motivation_level = self._assess_motivation(interactions, assessments)
        
        # 3. Calculate metrics
        metrics = self._calculate_learning_metrics(interactions, assessments)
        
        # 4. Create comprehensive embedding
        profile_embedding = self._create_profile_embedding_advanced(
            learning_style, skill_level, engagement_level, 
            interests, cognitive_style, metrics
        )
        
        # 5. Build complete profile
        profile = {
            'learner_id': learner_id,
            'profile_timestamp': datetime.now().isoformat(),
            'cognitive_profile': {
                'learning_style': learning_style,
                'cognitive_style': cognitive_style,
                'attention_span': metrics.get('avg_session_duration'),
                'memory_retention': metrics.get('retention_rate'),
                'problem_solving_approach': self._analyze_problem_solving(interactions)
            },
            'skill_profile': {
                'current_level': skill_level,
                'confidence_score': metrics.get('confidence_score'),
                'knowledge_gaps': self._identify_knowledge_gaps(assessments),
                'strengths': self._identify_strengths(assessments)
            },
            'behavioral_profile': {
                'engagement_level': engagement_level,
                'motivation_level': motivation_level,
                'consistency_score': metrics.get('consistency_score'),
                'preferred_learning_times': self._analyze_learning_times(interactions),
                'interaction_patterns': self._extract_interaction_patterns(interactions)
            },
            'interests_profile': {
                'primary_interests': interests.get('primary', []),
                'secondary_interests': interests.get('secondary', []),
                'interest_intensity': interests.get('intensity', {}),
                'exploration_tendency': metrics.get('exploration_rate')
            },
            'performance_metrics': metrics,
            'embeddings': {
                'profile_embedding': profile_embedding.tolist(),
                'skill_embedding': self._create_skill_embedding(assessments).tolist(),
                'behavior_embedding': self._create_behavior_embedding(interactions).tolist()
            },
            'metadata': {
                'profiling_version': '2.0',
                'analysis_depth': 'advanced',
                'confidence_scores': {
                    'learning_style': self._calculate_confidence(learning_style, preferences),
                    'skill_level': self._calculate_confidence(skill_level, assessments),
                    'engagement': self._calculate_confidence(engagement_level, interactions)
                }
            }
        }
        
        # 6. Save to memory
        self.save_to_memory(f"profile_{learner_id}", profile, {
            'timestamp': datetime.now(),
            'analysis_type': 'advanced',
            'learner_id': learner_id
        })
        
        self.profiler_logger.info(f"✅ Profile created for {learner_id}: "
                                  f"{learning_style.value} | {skill_level.value} | "
                                  f"{engagement_level.value}")
        
        return {
            "status": "success",
            "profile": profile,
            "summary": {
                "learner_id": learner_id,
                "learning_style": learning_style.value,
                "skill_level": skill_level.value,
                "engagement": engagement_level.value,
                "motivation": motivation_level,
                "confidence_score": metrics.get('confidence_score', 0)
            }
        }
    
    async def analyze_learning_patterns(self, interactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Deep analysis of learning patterns and behaviors
        """
        if not interactions:
            return {"status": "error", "message": "No interactions provided"}
        
        df = pd.DataFrame(interactions)
        
        # Temporal patterns
        temporal_patterns = self._analyze_temporal_patterns(df)
        
        # Behavioral patterns
        behavioral_patterns = self._analyze_behavioral_patterns(df)
        
        # Performance patterns
        performance_patterns = self._analyze_performance_patterns(df)
        
        # Learning efficiency
        efficiency_metrics = self._calculate_learning_efficiency(df)
        
        return {
            "status": "success",
            "temporal_patterns": temporal_patterns,
            "behavioral_patterns": behavioral_patterns,
            "performance_patterns": performance_patterns,
            "efficiency_metrics": efficiency_metrics,
            "anomalies_detected": self._detect_anomalies(df),
            "recommendations": self._generate_pattern_recommendations(
                temporal_patterns, behavioral_patterns, performance_patterns
            )
        }
    
    async def cluster_learners_advanced(self, learners_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Advanced clustering with multiple algorithms
        """
        self.profiler_logger.info(f"🧩 Clustering {len(learners_data)} learners")
        
        # Extract embeddings
        embeddings = []
        learner_ids = []
        profiles = []
        
        for learner in learners_data:
            if 'embeddings' in learner and 'profile_embedding' in learner['embeddings']:
                embedding = np.array(learner['embeddings']['profile_embedding'])
                embeddings.append(embedding)
                learner_ids.append(learner.get('learner_id'))
                profiles.append(learner)
        
        if not embeddings:
            return {"status": "error", "message": "No valid embeddings found"}
        
        embeddings = np.array(embeddings)
        
        # Apply dimensionality reduction for visualization
        embeddings_reduced = self.pca.fit_transform(embeddings)
        
        # Apply K-means clustering
        optimal_k = self._find_optimal_k(embeddings, max_k=min(10, len(embeddings) // 3))
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(embeddings)
        
        # Apply DBSCAN for density-based clustering
        dbscan = DBSCAN(eps=0.5, min_samples=2)
        dbscan_labels = dbscan.fit_predict(embeddings)
        
        # Analyze clusters
        cluster_analysis = self._analyze_clusters(profiles, kmeans_labels)
        
        # Create cluster profiles
        cluster_profiles = {}
        for cluster_id in range(optimal_k):
            cluster_learners = [learner_ids[i] for i in range(len(learner_ids)) 
                              if kmeans_labels[i] == cluster_id]
            
            if cluster_learners:  # Avoid empty clusters
                cluster_profile = self._create_cluster_profile(
                    [profiles[i] for i in range(len(profiles)) 
                     if kmeans_labels[i] == cluster_id]
                )
                cluster_profiles[cluster_id] = {
                    'learner_ids': cluster_learners,
                    'size': len(cluster_learners),
                    'profile': cluster_profile,
                    'centroid': kmeans.cluster_centers_[cluster_id].tolist()
                }
        
        self.clusters_created += len(cluster_profiles)
        
        return {
            "status": "success",
            "clustering_method": "kmeans_dbscan_hybrid",
            "optimal_clusters": optimal_k,
            "clusters": cluster_profiles,
            "cluster_analysis": cluster_analysis,
            "visualization_data": {
                "embeddings_2d": embeddings_reduced.tolist(),
                "labels": kmeans_labels.tolist(),
                "learner_ids": learner_ids
            },
            "statistics": {
                "total_learners": len(learner_ids),
                "clusters_created": len(cluster_profiles),
                "avg_cluster_size": len(learner_ids) / len(cluster_profiles),
                "silhouette_score": self._calculate_silhouette_score(embeddings, kmeans_labels)
            }
        }
    
    async def find_similar_learners(self, learner_id: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Find learners with similar profiles
        """
        # Get target learner profile
        target_profile = self.get_from_memory(f"profile_{learner_id}")
        if not target_profile:
            return {"status": "error", "message": f"Profile not found for {learner_id}"}
        
        target_embedding = np.array(target_profile['embeddings']['profile_embedding'])
        
        # Find all profiles in memory
        similar_learners = []
        for key in self.memory:
            if key.startswith("profile_") and key != f"profile_{learner_id}":
                profile = self.memory[key]["value"]
                if 'embeddings' in profile and 'profile_embedding' in profile['embeddings']:
                    embedding = np.array(profile['embeddings']['profile_embedding'])
                    similarity = self._cosine_similarity(target_embedding, embedding)
                    
                    similar_learners.append({
                        'learner_id': profile['learner_id'],
                        'similarity_score': float(similarity),
                        'learning_style': profile['cognitive_profile']['learning_style'].value,
                        'skill_level': profile['skill_profile']['current_level'].value,
                        'engagement': profile['behavioral_profile']['engagement_level'].value
                    })
        
        # Sort by similarity
        similar_learners.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return {
            "status": "success",
            "target_learner": learner_id,
            "similar_learners": similar_learners[:top_k],
            "similarity_metrics": {
                "total_candidates": len(similar_learners),
                "avg_similarity": np.mean([s['similarity_score'] for s in similar_learners]) if similar_learners else 0,
                "max_similarity": similar_learners[0]['similarity_score'] if similar_learners else 0
            }
        }
    
    async def predict_learning_trajectory(self, learner_profile: Dict, 
                                        target_content: Dict) -> Dict[str, Any]:
        """
        Predict learning trajectory and success probability
        """
        # Extract relevant features
        learner_skills = learner_profile['skill_profile']
        content_difficulty = target_content.get('difficulty', 3)
        content_type = target_content.get('type', 'theoretical')
        
        # Calculate alignment
        skill_alignment = self._calculate_skill_alignment(
            learner_skills['current_level'],
            content_difficulty
        )
        
        style_alignment = self._calculate_style_alignment(
            learner_profile['cognitive_profile']['learning_style'],
            target_content.get('delivery_methods', [])
        )
        
        # Predict outcomes
        predicted_outcomes = self._predict_outcomes(
            learner_profile, 
            target_content,
            skill_alignment,
            style_alignment
        )
        
        return {
            "status": "success",
            "prediction": predicted_outcomes,
            "alignment_scores": {
                "skill_alignment": skill_alignment,
                "style_alignment": style_alignment,
                "overall_alignment": (skill_alignment + style_alignment) / 2
            },
            "recommendations": self._generate_trajectory_recommendations(
                learner_profile, target_content, predicted_outcomes
            )
        }
    
    async def assess_cognitive_load(self, learner_profile: Dict, 
                                  content_difficulty: int) -> Dict[str, Any]:
        """
        Assess cognitive load for given content
        """
        # Factors affecting cognitive load
        intrinsic_load = content_difficulty / 5.0  # Normalized
        extraneous_load = self._calculate_extraneous_load(learner_profile)
        germane_load = self._calculate_germane_load(learner_profile)
        
        total_cognitive_load = intrinsic_load + extraneous_load - germane_load
        
        # Assess capacity
        cognitive_capacity = self._estimate_cognitive_capacity(learner_profile)
        
        # Load level
        if total_cognitive_load > cognitive_capacity * 1.2:
            load_level = "overload"
        elif total_cognitive_load > cognitive_capacity:
            load_level = "high"
        elif total_cognitive_load > cognitive_capacity * 0.7:
            load_level = "optimal"
        else:
            load_level = "low"
        
        return {
            "status": "success",
            "cognitive_load": {
                "intrinsic_load": intrinsic_load,
                "extraneous_load": extraneous_load,
                "germane_load": germane_load,
                "total_load": total_cognitive_load,
                "load_level": load_level
            },
            "capacity": {
                "cognitive_capacity": cognitive_capacity,
                "load_percentage": (total_cognitive_load / cognitive_capacity) * 100
            },
            "recommendations": self._generate_cognitive_load_recommendations(
                load_level, learner_profile
            )
        }
    
    # ========== PRIVATE HELPER METHODS ==========
    
    def _analyze_learning_style_advanced(self, preferences: Dict, 
                                        interactions: List[Dict]) -> LearningStyle:
        """Advanced learning style analysis using VARK model"""
        scores = {
            LearningStyle.VISUAL: 0,
            LearningStyle.AUDITORY: 0,
            LearningStyle.KINESTHETIC: 0,
            LearningStyle.READING_WRITING: 0
        }
        
        # Analyze preferences
        for style, score in preferences.get('style_preferences', {}).items():
            try:
                scores[LearningStyle(style)] += score
            except:
                pass
        
        # Analyze interactions
        for interaction in interactions:
            interaction_type = interaction.get('type', '')
            if 'video' in interaction_type or 'image' in interaction_type:
                scores[LearningStyle.VISUAL] += 1
            elif 'audio' in interaction_type or 'podcast' in interaction_type:
                scores[LearningStyle.AUDITORY] += 1
            elif 'interactive' in interaction_type or 'simulation' in interaction_type:
                scores[LearningStyle.KINESTHETIC] += 1
            elif 'reading' in interaction_type or 'text' in interaction_type:
                scores[LearningStyle.READING_WRITING] += 1
        
        # Determine dominant style
        max_score = max(scores.values())
        dominant_styles = [style for style, score in scores.items() if score == max_score]
        
        if len(dominant_styles) > 1:
            return LearningStyle.MULTIMODAL
        else:
            return dominant_styles[0]
    
    def _assess_skill_level_advanced(self, assessments: List[Dict], 
                                   interactions: List[Dict]) -> SkillLevel:
        """Advanced skill level assessment"""
        if not assessments:
            # Estimate from interactions
            completion_rate = len([i for i in interactions if i.get('status') == 'completed']) / max(1, len(interactions))
            if completion_rate > 0.8:
                return SkillLevel.ADVANCED
            elif completion_rate > 0.6:
                return SkillLevel.INTERMEDIATE
            else:
                return SkillLevel.BEGINNER
        
        # Calculate from assessments
        scores = [a.get('score', 0) for a in assessments if a.get('score') is not None]
        if not scores:
            return SkillLevel.BEGINNER
        
        avg_score = np.mean(scores)
        
        if avg_score >= 0.85:
            return SkillLevel.EXPERT
        elif avg_score >= 0.7:
            return SkillLevel.ADVANCED
        elif avg_score >= 0.5:
            return SkillLevel.INTERMEDIATE
        else:
            return SkillLevel.BEGINNER
    
    def _calculate_engagement_advanced(self, interactions: List[Dict]) -> EngagementLevel:
        """Advanced engagement calculation"""
        if not interactions:
            return EngagementLevel.LOW
        
        metrics = {
            'completion_rate': len([i for i in interactions if i.get('status') == 'completed']) / len(interactions),
            'avg_duration': np.mean([i.get('duration', 0) for i in interactions]),
            'frequency': len([i for i in interactions]) / 7,  # per week
            'interaction_depth': np.mean([i.get('depth', 1) for i in interactions])
        }
        
        # Calculate engagement score
        engagement_score = (
            metrics['completion_rate'] * 0.3 +
            min(metrics['avg_duration'] / 60, 1) * 0.3 +  # Normalize to 1 hour
            min(metrics['frequency'] / 10, 1) * 0.2 +     # Normalize to 10 per week
            metrics['interaction_depth'] * 0.2
        )
        
        if engagement_score >= 0.8:
            return EngagementLevel.VERY_HIGH
        elif engagement_score >= 0.6:
            return EngagementLevel.HIGH
        elif engagement_score >= 0.4:
            return EngagementLevel.MEDIUM
        elif engagement_score >= 0.2:
            return EngagementLevel.LOW
        else:
            return EngagementLevel.VERY_LOW
    
    def _create_profile_embedding_advanced(self, learning_style: LearningStyle,
                                          skill_level: SkillLevel,
                                          engagement: EngagementLevel,
                                          interests: Dict,
                                          cognitive_style: str,
                                          metrics: Dict) -> np.ndarray:
        """Create comprehensive profile embedding"""
        profile_text = (
            f"Learning style: {learning_style.value}. "
            f"Skill level: {skill_level.value}. "
            f"Engagement: {engagement.value}. "
            f"Interests: {', '.join(interests.get('primary', []))}. "
            f"Cognitive style: {cognitive_style}. "
            f"Performance: {metrics.get('avg_score', 0):.2f}. "
            f"Consistency: {metrics.get('consistency_score', 0):.2f}."
        )
        
        return embedding_manager.encode_single(profile_text)
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity"""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
    
    def _find_optimal_k(self, embeddings: np.ndarray, max_k: int = 10) -> int:
        """Find optimal number of clusters using elbow method"""
        inertias = []
        k_range = range(2, min(max_k + 1, len(embeddings)))
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(embeddings)
            inertias.append(kmeans.inertia_)
        
        # Simple elbow detection
        if len(inertias) < 3:
            return 2
        
        # Calculate second derivative
        second_deriv = np.diff(np.diff(inertias))
        if len(second_deriv) > 0:
            elbow_point = np.argmax(second_deriv) + 2  # +2 because of diff and 0-index
            return max(2, min(elbow_point, max_k))
        
        return 3
    
    def _calculate_silhouette_score(self, embeddings: np.ndarray, labels: np.ndarray) -> float:
        """Calculate silhouette score for clustering quality"""
        if len(set(labels)) < 2:
            return -1.0
        
        from sklearn.metrics import silhouette_score
        try:
            return float(silhouette_score(embeddings, labels))
        except:
            return -1.0
    
    def _analyze_clusters(self, profiles: List[Dict], labels: np.ndarray) -> Dict:
        """Analyze cluster characteristics"""
        unique_labels = set(labels)
        analysis = {}
        
        for label in unique_labels:
            cluster_profiles = [profiles[i] for i in range(len(profiles)) 
                              if labels[i] == label]
            
            # Extract common characteristics
            learning_styles = [p['cognitive_profile']['learning_style'].value 
                             for p in cluster_profiles]
            skill_levels = [p['skill_profile']['current_level'].value 
                          for p in cluster_profiles]
            
            analysis[label] = {
                'size': len(cluster_profiles),
                'dominant_learning_style': max(set(learning_styles), key=learning_styles.count),
                'dominant_skill_level': max(set(skill_levels), key=skill_levels.count),
                'avg_engagement': np.mean([p['behavioral_profile']['engagement_level'].value 
                                         for p in cluster_profiles])
            }
        
        return analysis
    
    def _create_cluster_profile(self, cluster_profiles: List[Dict]) -> Dict:
        """Create profile for a cluster"""
        if not cluster_profiles:
            return {}
        
        # Aggregate features
        all_interests = []
        for profile in cluster_profiles:
            all_interests.extend(profile['interests_profile'].get('primary_interests', []))
        
        return {
            'typical_learner': {
                'learning_style': max([p['cognitive_profile']['learning_style'].value 
                                      for p in cluster_profiles], 
                                     key=[p['cognitive_profile']['learning_style'].value 
                                          for p in cluster_profiles].count),
                'skill_level': max([p['skill_profile']['current_level'].value 
                                  for p in cluster_profiles], 
                                 key=[p['skill_profile']['current_level'].value 
                                      for p in cluster_profiles].count),
                'avg_confidence': np.mean([p['skill_profile'].get('confidence_score', 0) 
                                         for p in cluster_profiles])
            },
            'common_interests': list(set(all_interests))[:5],
            'learning_preferences': self._extract_cluster_preferences(cluster_profiles)
        }
    
    # Additional helper methods would be implemented here...
    # _extract_interests_advanced, _analyze_cognitive_style, _assess_motivation,
    # _calculate_learning_metrics, _analyze_problem_solving, etc.
    
    def _generate_pattern_recommendations(self, temporal: Dict, 
                                        behavioral: Dict, 
                                        performance: Dict) -> List[str]:
        """Generate personalized recommendations based on patterns"""
        recommendations = []
        
        # Time-based recommendations
        if temporal.get('preferred_hour') < 8 or temporal.get('preferred_hour') > 22:
            recommendations.append("Consider studying during daylight hours for better focus")
        
        # Behavior-based recommendations
        if behavioral.get('session_duration_avg', 0) > 120:
            recommendations.append("Try the Pomodoro technique: 25min study, 5min break")
        
        # Performance-based recommendations
        if performance.get('consistency_score', 0) < 0.5:
            recommendations.append("Establish a consistent study schedule")
        
        return recommendations
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get profiling agent performance report"""
        base_report = super().get_performance_report()
        
        base_report.update({
            "profiling_specific": {
                "profiles_processed": self.profiles_processed,
                "clusters_created": self.clusters_created,
                "avg_processing_time": self.performance_metrics["processing_time_total"] / 
                                      max(1, self.performance_metrics["messages_processed"]),
                "memory_usage_details": {
                    "profiles_stored": len([k for k in self.memory if k.startswith("profile_")]),
                    "clusters_stored": len([k for k in self.memory if k.startswith("cluster_")])
                }
            }
        })
        
        return base_report


# ========== USAGE EXAMPLE ==========
if __name__ == "__main__":
    """Example usage for testing"""
    import asyncio
    
    async def test_profiling_agent():
        agent = ProfilingAgent()
        
        # Test data
        test_learner = {
            "learner_id": "student_001",
            "preferences": {
                "style_preferences": {
                    "visual": 0.8,
                    "auditory": 0.4,
                    "kinesthetic": 0.2,
                    "reading_writing": 0.6
                }
            },
            "interactions": [
                {"type": "video_lecture", "duration": 45, "status": "completed", "score": 0.8},
                {"type": "quiz", "duration": 15, "status": "completed", "score": 0.7},
                {"type": "reading", "duration": 30, "status": "completed", "score": 0.9}
            ],
            "assessments": [
                {"type": "pre_test", "score": 0.65},
                {"type": "mid_term", "score": 0.75},
                {"type": "final", "score": 0.85}
            ]
        }
        
        # Test profiling
        message = AgentMessage(
            sender="orchestrator",
            receiver=agent.name,
            content={
                "action": "profile_learner",
                "learner_data": test_learner
            },
            message_type=MessageType.REQUEST
        )
        
        response = await agent.act(message)
        print("Profile created:", json.dumps(response.content, indent=2))
        
        # Get performance report
        print("\nPerformance Report:")
        print(json.dumps(agent.get_performance_report(), indent=2, default=str))
    
    # Run test
    asyncio.run(test_profiling_agent())