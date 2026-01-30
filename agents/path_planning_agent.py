"""
Advanced Path Planning Agent - Intelligent Learning Pathway Design
"""
from typing import Dict, Any, List, Optional, Tuple, Set, Deque
from datetime import datetime, timedelta
import heapq
import networkx as nx
from collections import deque, defaultdict
from enum import Enum
from dataclasses import dataclass
from pydantic import BaseModel, Field
import numpy as np
import asyncio

from agents.base_agent import BaseAgent, AgentMessage, MessageType
from utils.logger import setup_logger
from utils.embeddings import embedding_manager
from config import settings


class PathOptimizationMethod(str, Enum):
    """Path optimization methods"""
    TOPOLOGICAL_SORT = "topological_sort"
    SHORTEST_PATH = "shortest_path"
    MONTE_CARLO = "monte_carlo"
    GENETIC_ALGORITHM = "genetic_algorithm"
    REINFORCEMENT_LEARNING = "reinforcement_learning"
    HYBRID = "hybrid"


class PathMetric(str, Enum):
    """Path quality metrics"""
    COMPLETION_TIME = "completion_time"
    KNOWLEDGE_GAIN = "knowledge_gain"
    ENGAGEMENT = "engagement"
    COGNITIVE_LOAD = "cognitive_load"
    PERSONALIZATION = "personalization"
    EFFICIENCY = "efficiency"


class LearningPacing(str, Enum):
    """Learning pacing strategies"""
    ACCELERATED = "accelerated"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"
    ADAPTIVE = "adaptive"


@dataclass
class PathMetrics:
    """Comprehensive path metrics"""
    completion_time: int  # minutes
    knowledge_gain_score: float
    engagement_score: float
    cognitive_load_score: float
    personalization_score: float
    efficiency_score: float
    coherence_score: float
    difficulty_progression: str


class ContentNode(BaseModel):
    """Learning content as graph node"""
    id: str
    title: str
    type: str
    difficulty_level: float = Field(ge=0.0, le=1.0)  # 0-1 scale
    estimated_duration: int = Field(ge=5, le=180)  # minutes
    prerequisites: List[str] = []
    learning_objectives: List[str] = []
    topics: List[str] = []
    format_type: str = "mixed"
    engagement_potential: float = Field(ge=0.0, le=1.0)
    knowledge_contribution: Dict[str, float] = {}  # topic -> contribution
    
    class Config:
        arbitrary_types_allowed = True


class LearningPathSpecification(BaseModel):
    """Specification for learning path planning"""
    learner_profile: Dict[str, Any]
    content_nodes: List[ContentNode]
    learning_goals: List[str]
    time_constraint: Optional[int] = None  # minutes
    pacing_strategy: LearningPacing = LearningPacing.STANDARD
    optimization_priority: List[PathMetric] = [
        PathMetric.KNOWLEDGE_GAIN,
        PathMetric.COMPLETION_TIME,
        PathMetric.ENGAGEMENT
    ]
    
    class Config:
        arbitrary_types_allowed = True


class LearningPathResult(BaseModel):
    """Result of path planning"""
    path_id: str
    sequence: List[ContentNode]
    total_duration: int
    path_metrics: PathMetrics
    alternative_paths: List[List[ContentNode]]
    reasoning: Dict[str, Any]
    visualization_data: Optional[Dict[str, Any]] = None
    
    class Config:
        arbitrary_types_allowed = True


class PathPlanningAgent(BaseAgent):
    """
    Advanced AI-powered learning path planning agent
    
    Features:
    - Multi-objective optimization
    - Graph-based pathfinding with heuristics
    - Adaptive pacing strategies
    - Prerequisite-aware scheduling
    - Knowledge gap analysis
    - Multiple alternative paths
    - Real-time path adaptation
    """
    
    def __init__(self):
        super().__init__(
            name=settings.PATH_PLANNING_AGENT_NAME,
            role="Intelligent Learning Path Planning & Adaptive Sequencing",
            capabilities=[
                "graph_based_pathfinding",
                "multi_objective_optimization",
                "prerequisite_analysis",
                "knowledge_gap_detection",
                "adaptive_pacing",
                "path_quality_assessment",
                "alternative_path_generation",
                "real_time_path_adaptation"
            ]
        )
        
        self.planner_logger = setup_logger("PathPlanningAgent")
        
        # Graph structures
        self.content_graph = nx.DiGraph()  # Main content graph
        self.knowledge_graph = nx.Graph()  # Knowledge topic graph
        
        # Optimization models
        self.heuristic_weights = self._initialize_heuristics()
        
        # Performance tracking
        self.paths_generated = 0
        self.optimization_times = []
        
        # Cache for performance
        self.path_cache = {}
        
        # Register message handlers
        self.register_handler(MessageType.REQUEST, self._handle_path_request)
        
        self.planner_logger.info("🗺️ Advanced Path Planning Agent initialized")
    
    async def act(self, message: AgentMessage) -> AgentMessage:
        """
        Main action method with advanced path planning
        
        Supported actions:
        - 'plan_learning_path': Comprehensive path planning
        - 'optimize_existing_path': Path optimization
        - 'analyze_knowledge_gaps': Gap analysis
        - 'generate_alternative_paths': Multiple alternatives
        - 'adapt_path_progress': Real-time adaptation
        - 'assess_path_quality': Quality assessment
        - 'plan_multi_goal_path': Multiple learning goals
        - 'batch_plan_paths': Batch planning
        """
        try:
            self.status = "processing"
            action = message.content.get('action')
            
            self.planner_logger.info(f"🗺️ Processing path planning action: {action}")
            
            # Enhanced routing with validation
            action_handlers = {
                'plan_learning_path': self.plan_comprehensive_learning_path,
                'optimize_existing_path': self.optimize_learning_path,
                'analyze_knowledge_gaps': self.analyze_knowledge_gaps,
                'generate_alternative_paths': self.generate_alternative_paths,
                'adapt_path_progress': self.adapt_path_to_progress,
                'assess_path_quality': self.assess_path_quality,
                'plan_multi_goal_path': self.plan_multi_goal_path,
                'batch_plan_paths': self.batch_plan_paths,
                'visualize_learning_path': self.visualize_learning_path,
                'get_path_metrics': self.get_path_performance_metrics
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
            if "error" not in result and "path_id" in result:
                self.paths_generated += 1
            
            self.planner_logger.info(f"✅ Action '{action}' completed")
            self.status = "idle"
            
            return response
            
        except Exception as e:
            self.planner_logger.error(f"❌ Error in path planning: {str(e)}")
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
    
    async def plan_comprehensive_learning_path(
        self,
        specification: Dict[str, Any],
        optimization_method: PathOptimizationMethod = PathOptimizationMethod.HYBRID,
        generate_alternatives: bool = True,
        max_alternatives: int = 3
    ) -> Dict[str, Any]:
        """
        Plan comprehensive learning path with multi-objective optimization
        
        Args:
            specification: LearningPathSpecification-like dict
            optimization_method: Optimization algorithm to use
            generate_alternatives: Whether to generate alternative paths
            max_alternatives: Maximum number of alternative paths
        
        Returns:
            Optimal learning path with metrics and alternatives
        """
        import time
        start_time = time.time()
        
        self.planner_logger.info(f"📊 Planning comprehensive learning path using {optimization_method}")
        
        # Parse specification
        path_spec = self._parse_path_specification(specification)
        
        # Build graphs
        self._build_content_graph(path_spec.content_nodes)
        self._build_knowledge_graph(path_spec.content_nodes)
        
        # Analyze learner profile
        learner_analysis = self._analyze_learner_for_pathing(path_spec.learner_profile)
        
        # Identify starting nodes (based on current knowledge)
        start_nodes = self._identify_start_nodes(
            path_spec.content_nodes,
            learner_analysis
        )
        
        # Identify goal nodes (based on learning goals)
        goal_nodes = self._identify_goal_nodes(
            path_spec.content_nodes,
            path_spec.learning_goals
        )
        
        if not goal_nodes:
            return {
                "status": "error",
                "message": "No content matches the learning goals",
                "learning_goals": path_spec.learning_goals
            }
        
        # Generate optimal path
        optimal_path = await self._generate_optimal_path(
            start_nodes=start_nodes,
            goal_nodes=goal_nodes,
            learner_analysis=learner_analysis,
            optimization_method=optimization_method,
            time_constraint=path_spec.time_constraint,
            pacing_strategy=path_spec.pacing_strategy,
            optimization_priority=path_spec.optimization_priority
        )
        
        # Generate alternative paths if requested
        alternative_paths = []
        if generate_alternatives and optimal_path:
            alternative_paths = await self._generate_alternative_paths(
                start_nodes=start_nodes,
                goal_nodes=goal_nodes,
                learner_analysis=learner_analysis,
                optimal_path=optimal_path,
                max_alternatives=max_alternatives,
                optimization_method=optimization_method
            )
        
        # Calculate comprehensive metrics
        path_metrics = self._calculate_path_metrics(
            optimal_path, 
            learner_analysis, 
            path_spec
        )
        
        # Generate reasoning
        reasoning = self._generate_path_reasoning(
            optimal_path, 
            learner_analysis, 
            path_spec, 
            path_metrics
        )
        
        # Generate visualization data
        visualization_data = self._generate_visualization_data(
            optimal_path, 
            alternative_paths, 
            path_metrics
        )
        
        # Create result
        path_id = f"path_{datetime.now().timestamp()}"
        result = LearningPathResult(
            path_id=path_id,
            sequence=optimal_path,
            total_duration=sum(node.estimated_duration for node in optimal_path),
            path_metrics=path_metrics,
            alternative_paths=alternative_paths,
            reasoning=reasoning,
            visualization_data=visualization_data
        )
        
        # Save to memory
        self.save_to_memory(path_id, {
            "result": result.dict(),
            "specification": path_spec.dict(),
            "learner_profile": path_spec.learner_profile,
            "generated_at": datetime.now()
        })
        
        # Update performance tracking
        execution_time = time.time() - start_time
        self.optimization_times.append(execution_time)
        
        self.planner_logger.info(
            f"✅ Path planned with {len(optimal_path)} nodes, "
            f"duration: {result.total_duration}min, "
            f"optimization: {execution_time:.2f}s"
        )
        
        return {
            "status": "success",
            "path_id": path_id,
            "result": result.dict(),
            "optimization_details": {
                "method": optimization_method,
                "execution_time": execution_time,
                "nodes_considered": len(path_spec.content_nodes),
                "graph_size": self.content_graph.number_of_nodes()
            }
        }
    
    async def optimize_learning_path(
        self,
        existing_path: List[Dict[str, Any]],
        learner_profile: Dict[str, Any],
        optimization_criteria: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Optimize an existing learning path
        
        Args:
            existing_path: Current learning path
            learner_profile: Learner profile for personalization
            optimization_criteria: Criteria for optimization
        
        Returns:
            Optimized learning path
        """
        self.planner_logger.info(f"⚡ Optimizing existing path with {len(existing_path)} nodes")
        
        # Convert to ContentNode objects
        existing_nodes = [ContentNode(**node) for node in existing_path]
        
        # Analyze current path
        current_analysis = self._analyze_existing_path(existing_nodes)
        
        # Identify optimization opportunities
        optimization_opportunities = self._identify_optimization_opportunities(
            existing_nodes, 
            current_analysis
        )
        
        # Apply optimization strategies
        optimized_path = self._apply_optimization_strategies(
            existing_nodes,
            optimization_opportunities,
            optimization_criteria,
            learner_profile
        )
        
        # Calculate improvement metrics
        improvement_metrics = self._calculate_improvement_metrics(
            existing_nodes, 
            optimized_path, 
            learner_profile
        )
        
        return {
            "status": "success",
            "optimized_path": [node.dict() for node in optimized_path],
            "improvement_metrics": improvement_metrics,
            "optimization_applied": optimization_opportunities.get('applied_strategies', []),
            "before_after_comparison": self._compare_paths(
                existing_nodes, 
                optimized_path, 
                learner_profile
            )
        }
    
    async def analyze_knowledge_gaps(
        self,
        learner_profile: Dict[str, Any],
        content_nodes: List[Dict[str, Any]],
        target_knowledge: List[str]
    ) -> Dict[str, Any]:
        """
        Analyze knowledge gaps and suggest bridging content
        
        Args:
            learner_profile: Current learner knowledge state
            content_nodes: Available content
            target_knowledge: Desired knowledge state
        
        Returns:
            Gap analysis with bridging recommendations
        """
        self.planner_logger.info(f"🔍 Analyzing knowledge gaps for {len(target_knowledge)} target topics")
        
        # Convert to ContentNode objects
        content_nodes = [ContentNode(**node) for node in content_nodes]
        
        # Analyze current knowledge state
        current_knowledge = self._extract_current_knowledge(learner_profile)
        
        # Identify gaps
        knowledge_gaps = self._identify_knowledge_gaps(
            current_knowledge, 
            target_knowledge
        )
        
        # Find bridging content
        bridging_content = self._find_bridging_content(
            knowledge_gaps, 
            content_nodes, 
            current_knowledge
        )
        
        # Calculate gap metrics
        gap_metrics = self._calculate_gap_metrics(
            knowledge_gaps, 
            bridging_content
        )
        
        # Generate learning recommendations
        recommendations = self._generate_gap_recommendations(
            knowledge_gaps, 
            bridging_content, 
            learner_profile
        )
        
        return {
            "status": "success",
            "gap_analysis": {
                "current_knowledge_state": current_knowledge,
                "target_knowledge_state": target_knowledge,
                "identified_gaps": knowledge_gaps,
                "gap_severity": gap_metrics.get('severity_scores', {}),
                "estimated_time_to_close": gap_metrics.get('estimated_time', 0)
            },
            "bridging_recommendations": bridging_content,
            "learning_plan": recommendations,
            "gap_metrics": gap_metrics
        }
    
    async def generate_alternative_paths(
        self,
        optimal_path: List[Dict[str, Any]],
        learner_profile: Dict[str, Any],
        max_alternatives: int = 3,
        diversity_factor: float = 0.7
    ) -> Dict[str, Any]:
        """
        Generate diverse alternative learning paths
        
        Args:
            optimal_path: The optimal path (for comparison)
            learner_profile: Learner profile for personalization
            max_alternatives: Maximum number of alternatives to generate
            diversity_factor: How different alternatives should be (0-1)
        
        Returns:
            Set of alternative paths with comparisons
        """
        self.planner_logger.info(f"🔄 Generating up to {max_alternatives} alternative paths")
        
        # Convert to ContentNode objects
        optimal_path_nodes = [ContentNode(**node) for node in optimal_path]
        
        # Extract path characteristics
        path_characteristics = self._extract_path_characteristics(optimal_path_nodes)
        
        # Generate diverse alternatives
        alternative_paths = await self._generate_diverse_alternatives(
            optimal_path_nodes,
            learner_profile,
            max_alternatives,
            diversity_factor
        )
        
        # Compare alternatives
        comparison = self._compare_alternative_paths(
            optimal_path_nodes,
            alternative_paths,
            learner_profile
        )
        
        # Generate recommendations
        recommendations = self._generate_alternative_recommendations(
            optimal_path_nodes,
            alternative_paths,
            comparison,
            learner_profile
        )
        
        return {
            "status": "success",
            "optimal_path": [node.dict() for node in optimal_path_nodes],
            "alternative_paths": [
                [node.dict() for node in path] for path in alternative_paths
            ],
            "path_comparison": comparison,
            "recommendations": recommendations,
            "diversity_scores": [
                self._calculate_path_diversity(optimal_path_nodes, alt_path)
                for alt_path in alternative_paths
            ]
        }
    
    async def adapt_path_to_progress(
        self,
        current_path: List[Dict[str, Any]],
        learner_progress: Dict[str, Any],
        performance_data: Dict[str, Any],
        adaptation_strategy: str = "progressive"
    ) -> Dict[str, Any]:
        """
        Adapt learning path based on learner progress
        
        Args:
            current_path: Current learning path
            learner_progress: Progress data (completion, scores, etc.)
            performance_data: Performance metrics
            adaptation_strategy: Strategy for adaptation
        
        Returns:
            Adapted learning path
        """
        self.planner_logger.info(f"🎯 Adapting path based on learner progress")
        
        # Convert to ContentNode objects
        current_path_nodes = [ContentNode(**node) for node in current_path]
        
        # Analyze progress
        progress_analysis = self._analyze_learner_progress(
            learner_progress,
            performance_data,
            current_path_nodes
        )
        
        # Determine adaptation needed
        adaptation_needed = self._determine_adaptation_needed(
            progress_analysis,
            adaptation_strategy
        )
        
        if not adaptation_needed.get('needs_adaptation', False):
            return {
                "status": "success",
                "message": "No adaptation needed at this time",
                "current_path": [node.dict() for node in current_path_nodes],
                "progress_assessment": progress_analysis
            }
        
        # Apply adaptation
        adapted_path = self._apply_progress_adaptation(
            current_path_nodes,
            adaptation_needed,
            learner_progress,
            adaptation_strategy
        )
        
        # Calculate adaptation impact
        adaptation_impact = self._calculate_adaptation_impact(
            current_path_nodes,
            adapted_path,
            progress_analysis
        )
        
        return {
            "status": "success",
            "adaptation_applied": adaptation_needed.get('adaptation_type', 'none'),
            "original_path": [node.dict() for node in current_path_nodes],
            "adapted_path": [node.dict() for node in adapted_path],
            "adaptation_reasoning": adaptation_needed.get('reasoning', ''),
            "progress_assessment": progress_analysis,
            "adaptation_impact": adaptation_impact,
            "next_checkpoint": self._calculate_next_checkpoint(adapted_path)
        }
    
    async def assess_path_quality(
        self,
        learning_path: List[Dict[str, Any]],
        learner_profile: Dict[str, Any],
        quality_criteria: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive quality assessment of learning path
        
        Args:
            learning_path: Path to assess
            learner_profile: Learner profile for personalization assessment
            quality_criteria: Specific criteria to evaluate
        
        Returns:
            Comprehensive quality assessment
        """
        self.planner_logger.info(f"📈 Assessing path quality for {len(learning_path)} nodes")
        
        # Convert to ContentNode objects
        path_nodes = [ContentNode(**node) for node in learning_path]
        
        # Default quality criteria
        criteria = quality_criteria or {
            "pedagogical_soundness": True,
            "personalization_fit": True,
            "cognitive_load_balance": True,
            "engagement_potential": True,
            "efficiency": True,
            "coherence": True
        }
        
        assessment_results = {}
        
        # Apply each quality assessment
        if criteria.get("pedagogical_soundness", True):
            assessment_results["pedagogical_soundness"] = \
                self._assess_pedagogical_soundness(path_nodes, learner_profile)
        
        if criteria.get("personalization_fit", True):
            assessment_results["personalization_fit"] = \
                self._assess_personalization_fit(path_nodes, learner_profile)
        
        if criteria.get("cognitive_load_balance", True):
            assessment_results["cognitive_load_balance"] = \
                self._assess_cognitive_load_balance(path_nodes, learner_profile)
        
        if criteria.get("engagement_potential", True):
            assessment_results["engagement_potential"] = \
                self._assess_engagement_potential(path_nodes, learner_profile)
        
        if criteria.get("efficiency", True):
            assessment_results["efficiency"] = \
                self._assess_path_efficiency(path_nodes)
        
        if criteria.get("coherence", True):
            assessment_results["coherence"] = \
                self._assess_path_coherence(path_nodes)
        
        # Calculate overall quality score
        quality_scores = [r.get('score', 0) for r in assessment_results.values() if 'score' in r]
        overall_score = sum(quality_scores) / len(quality_scores) if quality_scores else 0
        
        # Determine quality level
        quality_level = self._determine_quality_level(overall_score)
        
        # Generate improvement recommendations
        recommendations = self._generate_quality_recommendations(
            assessment_results,
            path_nodes,
            learner_profile
        )
        
        return {
            "status": "success",
            "assessment_results": assessment_results,
            "overall_quality_score": overall_score,
            "quality_level": quality_level,
            "recommendations": recommendations,
            "strengths": self._identify_path_strengths(assessment_results),
            "weaknesses": self._identify_path_weaknesses(assessment_results)
        }
    
    async def plan_multi_goal_path(
        self,
        learner_profile: Dict[str, Any],
        content_nodes: List[Dict[str, Any]],
        learning_goals: List[Dict[str, Any]],
        goal_priorities: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Plan learning path for multiple learning goals
        
        Args:
            learner_profile: Learner profile
            content_nodes: Available content
            learning_goals: List of learning goals with metadata
            goal_priorities: Priority weights for each goal
        
        Returns:
            Multi-goal optimized learning path
        """
        self.planner_logger.info(f"🎯 Planning path for {len(learning_goals)} learning goals")
        
        # Convert to ContentNode objects
        content_nodes = [ContentNode(**node) for node in content_nodes]
        
        # Build multi-goal graph
        multi_goal_graph = self._build_multi_goal_graph(
            content_nodes, 
            learning_goals
        )
        
        # Assign goal priorities
        if not goal_priorities:
            goal_priorities = [1.0] * len(learning_goals)
        
        # Find Pareto-optimal paths
        pareto_paths = await self._find_pareto_optimal_paths(
            learner_profile,
            content_nodes,
            learning_goals,
            goal_priorities,
            multi_goal_graph
        )
        
        # Select best path based on weighted sum
        best_path = self._select_best_multi_goal_path(
            pareto_paths,
            goal_priorities,
            learner_profile
        )
        
        # Calculate goal achievement metrics
        goal_achievement = self._calculate_goal_achievement(
            best_path,
            learning_goals,
            learner_profile
        )
        
        return {
            "status": "success",
            "multi_goal_path": [node.dict() for node in best_path],
            "goal_achievement": goal_achievement,
            "pareto_front_size": len(pareto_paths),
            "goal_coverage": self._calculate_goal_coverage(best_path, learning_goals),
            "tradeoff_analysis": self._analyze_goal_tradeoffs(pareto_paths, learning_goals)
        }
    
    async def batch_plan_paths(
        self,
        specifications: List[Dict[str, Any]],
        batch_size: int = 5
    ) -> Dict[str, Any]:
        """
        Batch plan learning paths for multiple learners/specifications
        """
        self.planner_logger.info(f"⚡ Batch planning {len(specifications)} learning paths")
        
        results = []
        for i in range(0, len(specifications), batch_size):
            batch = specifications[i:i + batch_size]
            
            # Process batch in parallel
            batch_tasks = [
                self.plan_comprehensive_learning_path(spec)
                for spec in batch
            ]
            
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            
            for spec, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    results.append({
                        "specification": spec,
                        "status": "error",
                        "error": str(result)
                    })
                else:
                    results.append({
                        "specification": spec,
                        "status": "success",
                        "result": result
                    })
        
        # Batch statistics
        successful = sum(1 for r in results if r["status"] == "success")
        
        return {
            "status": "success",
            "batch_id": f"batch_path_{datetime.now().timestamp()}",
            "results": results,
            "statistics": {
                "total": len(results),
                "successful": successful,
                "failed": len(results) - successful,
                "success_rate": successful / len(results) if results else 0,
                "avg_planning_time": np.mean(self.optimization_times[-len(specifications):]) 
                if len(self.optimization_times) >= len(specifications) else 0
            }
        }
    
    async def visualize_learning_path(
        self,
        learning_path: List[Dict[str, Any]],
        visualization_type: str = "interactive"
    ) -> Dict[str, Any]:
        """
        Generate visualization data for learning path
        
        Args:
            learning_path: Path to visualize
            visualization_type: Type of visualization
        
        Returns:
            Visualization data in various formats
        """
        self.planner_logger.info(f"📊 Generating {visualization_type} visualization")
        
        # Convert to ContentNode objects
        path_nodes = [ContentNode(**node) for node in learning_path]
        
        # Generate visualization data based on type
        visualization_generators = {
            "interactive": self._generate_interactive_visualization,
            "timeline": self._generate_timeline_visualization,
            "graph": self._generate_graph_visualization,
            "radar": self._generate_radar_visualization,
            "gantt": self._generate_gantt_visualization
        }
        
        generator = visualization_generators.get(
            visualization_type, 
            self._generate_interactive_visualization
        )
        
        visualization_data = generator(path_nodes)
        
        return {
            "status": "success",
            "visualization_type": visualization_type,
            "data": visualization_data,
            "metadata": {
                "path_length": len(path_nodes),
                "total_duration": sum(node.estimated_duration for node in path_nodes),
                "formats_available": list(visualization_generators.keys())
            }
        }
    
    async def get_path_performance_metrics(
        self,
        path_history: List[Dict[str, Any]],
        time_window_days: int = 30
    ) -> Dict[str, Any]:
        """
        Get performance metrics for path planning over time
        
        Args:
            path_history: History of generated paths
            time_window_days: Time window for analysis
        
        Returns:
            Performance metrics and insights
        """
        self.planner_logger.info(f"📈 Analyzing path performance metrics")
        
        # Filter recent paths
        cutoff_date = datetime.now() - timedelta(days=time_window_days)
        recent_paths = [
            path for path in path_history
            if datetime.fromisoformat(path.get('generated_at', '')) > cutoff_date
        ]
        
        if not recent_paths:
            return {
                "status": "success",
                "message": f"No paths found in last {time_window_days} days",
                "time_window_days": time_window_days
            }
        
        # Calculate metrics
        metrics = self._calculate_performance_metrics(recent_paths)
        
        # Generate insights
        insights = self._generate_performance_insights(metrics, recent_paths)
        
        # Identify trends
        trends = self._identify_performance_trends(recent_paths)
        
        return {
            "status": "success",
            "performance_metrics": metrics,
            "insights": insights,
            "trends": trends,
            "summary": {
                "total_paths_analyzed": len(recent_paths),
                "time_window_days": time_window_days,
                "avg_path_length": metrics.get('avg_path_length', 0),
                "avg_optimization_time": metrics.get('avg_optimization_time', 0),
                "success_rate": metrics.get('success_rate', 0)
            }
        }
    
    # ========== PRIVATE HELPER METHODS ==========
    
    def _initialize_heuristics(self) -> Dict[str, float]:
        """Initialize heuristic weights for path optimization"""
        return {
            "knowledge_gain": 0.35,
            "completion_time": 0.25,
            "engagement": 0.20,
            "cognitive_load": 0.10,
            "personalization": 0.10
        }
    
    def _parse_path_specification(self, spec_dict: Dict) -> LearningPathSpecification:
        """Parse path specification"""
        return LearningPathSpecification(**spec_dict)
    
    def _build_content_graph(self, content_nodes: List[ContentNode]):
        """Build directed graph of content with prerequisites"""
        self.content_graph.clear()
        
        # Add nodes
        for node in content_nodes:
            self.content_graph.add_node(
                node.id,
                content=node,
                difficulty=node.difficulty_level,
                duration=node.estimated_duration,
                topics=node.topics
            )
        
        # Add edges (prerequisites)
        for node in content_nodes:
            for prereq_id in node.prerequisites:
                if prereq_id in self.content_graph:
                    self.content_graph.add_edge(prereq_id, node.id)
    
    def _build_knowledge_graph(self, content_nodes: List[ContentNode]):
        """Build knowledge topic graph"""
        self.knowledge_graph.clear()
        
        # Extract all unique topics
        all_topics = set()
        for node in content_nodes:
            all_topics.update(node.topics)
        
        # Add topic nodes
        for topic in all_topics:
            self.knowledge_graph.add_node(topic)
        
        # Add edges based on co-occurrence in content
        for node in content_nodes:
            topics = node.topics
            for i in range(len(topics)):
                for j in range(i + 1, len(topics)):
                    if self.knowledge_graph.has_edge(topics[i], topics[j]):
                        self.knowledge_graph[topics[i]][topics[j]]['weight'] += 1
                    else:
                        self.knowledge_graph.add_edge(topics[i], topics[j], weight=1)
    
    def _analyze_learner_for_pathing(self, learner_profile: Dict) -> Dict:
        """Analyze learner profile for path planning"""
        return {
            "skill_level": learner_profile.get('skill_profile', {}).get('current_level', 'intermediate'),
            "learning_style": learner_profile.get('cognitive_profile', {}).get('learning_style', 'multimodal'),
            "knowledge_state": self._extract_knowledge_state(learner_profile),
            "preferred_pacing": learner_profile.get('behavioral_profile', {}).get('preferred_pacing', 'standard'),
            "available_time": learner_profile.get('constraints', {}).get('available_time_per_day', 60),
            "interest_topics": learner_profile.get('interests_profile', {}).get('primary_interests', []),
            "learning_objectives": learner_profile.get('learning_objectives', [])
        }
    
    def _identify_start_nodes(self, content_nodes: List[ContentNode], 
                            learner_analysis: Dict) -> List[str]:
        """Identify appropriate starting nodes based on current knowledge"""
        start_nodes = []
        
        # Find nodes with no prerequisites or prerequisites already known
        for node in content_nodes:
            if not node.prerequisites:
                start_nodes.append(node.id)
            else:
                # Check if all prerequisites are in known knowledge
                known_topics = set(learner_analysis.get('knowledge_state', {}).keys())
                node_topics = set(node.topics)
                
                # Simple heuristic: if >50% of prerequisite topics are known
                if len(node_topics.intersection(known_topics)) / max(1, len(node_topics)) > 0.5:
                    start_nodes.append(node.id)
        
        return start_nodes[:10]  # Limit to 10 starting nodes
    
    def _identify_goal_nodes(self, content_nodes: List[ContentNode], 
                           learning_goals: List[str]) -> List[str]:
        """Identify content nodes that contribute to learning goals"""
        goal_nodes = []
        
        for node in content_nodes:
            # Check if node contributes to any learning goal
            for goal in learning_goals:
                if self._content_matches_goal(node, goal):
                    goal_nodes.append(node.id)
                    break
        
        return list(set(goal_nodes))  # Remove duplicates
    
    async def _generate_optimal_path(
        self,
        start_nodes: List[str],
        goal_nodes: List[str],
        learner_analysis: Dict,
        optimization_method: PathOptimizationMethod,
        time_constraint: Optional[int],
        pacing_strategy: LearningPacing,
        optimization_priority: List[PathMetric]
    ) -> List[ContentNode]:
        """Generate optimal path using selected optimization method"""
        
        # Check cache first
        cache_key = self._create_cache_key(
            start_nodes, goal_nodes, learner_analysis, optimization_method
        )
        
        if cache_key in self.path_cache:
            self.planner_logger.debug("Using cached path")
            return self.path_cache[cache_key]
        
        # Generate path based on optimization method
        if optimization_method == PathOptimizationMethod.TOPOLOGICAL_SORT:
            path_nodes = self._topological_sort_path(
                start_nodes, goal_nodes, learner_analysis
            )
        elif optimization_method == PathOptimizationMethod.SHORTEST_PATH:
            path_nodes = self._shortest_path_optimization(
                start_nodes, goal_nodes, learner_analysis, time_constraint
            )
        elif optimization_method == PathOptimizationMethod.HYBRID:
            path_nodes = await self._hybrid_optimization(
                start_nodes, goal_nodes, learner_analysis, 
                time_constraint, pacing_strategy, optimization_priority
            )
        else:
            # Default to topological sort
            path_nodes = self._topological_sort_path(start_nodes, goal_nodes, learner_analysis)
        
        # Cache the result
        if path_nodes:
            self.path_cache[cache_key] = path_nodes
        
        return path_nodes
    
    def _topological_sort_path(self, start_nodes: List[str], 
                             goal_nodes: List[str], 
                             learner_analysis: Dict) -> List[ContentNode]:
        """Generate path using topological sort with heuristics"""
        # Get all nodes in graph
        all_nodes = list(self.content_graph.nodes())
        
        # Perform topological sort
        try:
            topological_order = list(nx.topological_sort(self.content_graph))
        except nx.NetworkXUnfeasible:
            # Graph has cycles, use simple order
            topological_order = all_nodes
        
        # Filter and order nodes
        path_node_ids = []
        visited = set()
        
        for node_id in topological_order:
            if node_id in visited:
                continue
            
            # Check if this node is reachable from start and leads to goal
            if self._is_relevant_node(node_id, start_nodes, goal_nodes):
                # Add node and its prerequisites
                self._add_node_with_prerequisites(node_id, visited, path_node_ids)
        
        # Convert to ContentNode objects
        return self._ids_to_content_nodes(path_node_ids)
    
    def _shortest_path_optimization(self, start_nodes: List[str], 
                                  goal_nodes: List[str],
                                  learner_analysis: Dict,
                                  time_constraint: Optional[int]) -> List[ContentNode]:
        """Optimize path using shortest path algorithms with weighted edges"""
        
        # Create weighted graph for Dijkstra
        weighted_graph = self.content_graph.copy()
        
        # Add weights based on learner preferences
        for u, v in weighted_graph.edges():
            # Weight = 1/difficulty_match * duration_factor
            node_u = weighted_graph.nodes[u]['content']
            node_v = weighted_graph.nodes[v]['content']
            
            difficulty_match = self._calculate_difficulty_match(
                node_u.difficulty_level, 
                node_v.difficulty_level,
                learner_analysis['skill_level']
            )
            
            duration_factor = node_v.estimated_duration / 60.0  # Normalize to hours
            
            weight = (1.0 / max(difficulty_match, 0.1)) * duration_factor
            weighted_graph[u][v]['weight'] = weight
        
        # Find shortest path from each start to each goal
        best_path = []
        best_score = float('inf')
        
        for start in start_nodes:
            for goal in goal_nodes:
                try:
                    path_ids = nx.shortest_path(weighted_graph, start, goal, weight='weight')
                    
                    # Calculate path score
                    path_score = self._calculate_path_score(
                        self._ids_to_content_nodes(path_ids),
                        learner_analysis,
                        time_constraint
                    )
                    
                    if path_score < best_score:
                        best_score = path_score
                        best_path = path_ids
                except nx.NetworkXNoPath:
                    continue
        
        return self._ids_to_content_nodes(best_path)
    
    async def _hybrid_optimization(self, start_nodes: List[str], 
                                 goal_nodes: List[str],
                                 learner_analysis: Dict,
                                 time_constraint: Optional[int],
                                 pacing_strategy: LearningPacing,
                                 optimization_priority: List[PathMetric]) -> List[ContentNode]:
        """Hybrid optimization combining multiple methods"""
        
        # Generate candidate paths using different methods
        candidate_paths = []
        
        # Method 1: Topological sort
        topological_path = self._topological_sort_path(start_nodes, goal_nodes, learner_analysis)
        if topological_path:
            candidate_paths.append(("topological", topological_path))
        
        # Method 2: Shortest path
        shortest_path = self._shortest_path_optimization(
            start_nodes, goal_nodes, learner_analysis, time_constraint
        )
        if shortest_path:
            candidate_paths.append(("shortest", shortest_path))
        
        # Method 3: Greedy heuristic
        greedy_path = self._greedy_heuristic_path(
            start_nodes, goal_nodes, learner_analysis, optimization_priority
        )
        if greedy_path:
            candidate_paths.append(("greedy", greedy_path))
        
        # Evaluate candidates
        best_path = None
        best_score = -float('inf')
        
        for method, path in candidate_paths:
            path_score = self._evaluate_path(
                path, 
                learner_analysis, 
                time_constraint,
                pacing_strategy,
                optimization_priority
            )
            
            if path_score > best_score:
                best_score = path_score
                best_path = path
        
        return best_path or []
    
    def _calculate_path_metrics(self, path: List[ContentNode], 
                              learner_analysis: Dict,
                              path_spec: LearningPathSpecification) -> PathMetrics:
        """Calculate comprehensive path metrics"""
        
        if not path:
            return PathMetrics(
                completion_time=0,
                knowledge_gain_score=0,
                engagement_score=0,
                cognitive_load_score=0,
                personalization_score=0,
                efficiency_score=0,
                coherence_score=0,
                difficulty_progression="none"
            )
        
        total_duration = sum(node.estimated_duration for node in path)
        
        # Calculate individual metrics
        knowledge_gain = self._calculate_knowledge_gain(path, learner_analysis)
        engagement = self._calculate_engagement_score(path, learner_analysis)
        cognitive_load = self._calculate_cognitive_load(path, learner_analysis)
        personalization = self._calculate_personalization_score(path, learner_analysis)
        efficiency = self._calculate_efficiency_score(path, total_duration, path_spec.time_constraint)
        coherence = self._calculate_coherence_score(path)
        difficulty_prog = self._analyze_difficulty_progression(path)
        
        return PathMetrics(
            completion_time=total_duration,
            knowledge_gain_score=knowledge_gain,
            engagement_score=engagement,
            cognitive_load_score=cognitive_load,
            personalization_score=personalization,
            efficiency_score=efficiency,
            coherence_score=coherence,
            difficulty_progression=difficulty_prog
        )
    
    def _generate_path_reasoning(self, path: List[ContentNode],
                               learner_analysis: Dict,
                               path_spec: LearningPathSpecification,
                               path_metrics: PathMetrics) -> Dict[str, Any]:
        """Generate detailed reasoning for the chosen path"""
        
        reasoning = {
            "summary": self._generate_path_summary(path, learner_analysis),
            "pedagogical_rationale": self._generate_pedagogical_rationale(path),
            "personalization_factors": self._list_personalization_factors(path, learner_analysis),
            "difficulty_progression_explanation": self._explain_difficulty_progression(
                path, path_metrics.difficulty_progression
            ),
            "time_optimization": self._explain_time_optimization(path, path_spec.time_constraint),
            "alternative_considerations": self._list_alternative_considerations(path, learner_analysis),
            "recommendations": self._generate_path_recommendations(path, learner_analysis)
        }
        
        return reasoning
    
    def _generate_visualization_data(self, optimal_path: List[ContentNode],
                                   alternative_paths: List[List[ContentNode]],
                                   path_metrics: PathMetrics) -> Dict[str, Any]:
        """Generate data for path visualization"""
        
        return {
            "optimal_path": {
                "nodes": [
                    {
                        "id": node.id,
                        "title": node.title,
                        "difficulty": node.difficulty_level,
                        "duration": node.estimated_duration,
                        "type": node.type
                    }
                    for node in optimal_path
                ],
                "edges": self._extract_path_edges(optimal_path),
                "metrics": path_metrics.__dict__
            },
            "alternative_paths": [
                {
                    "nodes": [
                        {
                            "id": node.id,
                            "title": node.title,
                            "difficulty": node.difficulty_level
                        }
                        for node in path
                    ],
                    "score": self._calculate_path_score_simple(path)
                }
                for path in alternative_paths
            ],
            "graph_structure": self._extract_graph_structure(optimal_path),
            "timeline_data": self._generate_timeline_data(optimal_path)
        }
    
    # Additional helper methods would be implemented here...
    # _greedy_heuristic_path, _calculate_knowledge_gain, _calculate_engagement_score, etc.
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report"""
        base_report = super().get_performance_report()
        
        base_report.update({
            "path_planning_metrics": {
                "paths_generated": self.paths_generated,
                "avg_optimization_time": np.mean(self.optimization_times) if self.optimization_times else 0,
                "cache_hit_rate": len(self.path_cache) / max(1, self.paths_generated),
                "graph_statistics": {
                    "content_nodes": self.content_graph.number_of_nodes(),
                    "content_edges": self.content_graph.number_of_edges(),
                    "knowledge_nodes": self.knowledge_graph.number_of_nodes(),
                    "knowledge_edges": self.knowledge_graph.number_of_edges()
                }
            }
        })
        
        return base_report


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    """Test the path planning agent"""
    import asyncio
    
    async def test_path_planning():
        agent = PathPlanningAgent()
        
        # Test data
        content_nodes = [
            ContentNode(
                id="python_basics",
                title="Python Basics",
                type="tutorial",
                difficulty_level=0.2,
                estimated_duration=120,
                prerequisites=[],
                topics=["python", "programming", "basics"],
                engagement_potential=0.8
            ),
            ContentNode(
                id="functions",
                title="Python Functions",
                type="tutorial",
                difficulty_level=0.4,
                estimated_duration=90,
                prerequisites=["python_basics"],
                topics=["python", "functions", "programming"],
                engagement_potential=0.7
            ),
            ContentNode(
                id="oop",
                title="Object-Oriented Programming",
                type="tutorial",
                difficulty_level=0.6,
                estimated_duration=150,
                prerequisites=["python_basics", "functions"],
                topics=["python", "oop", "programming"],
                engagement_potential=0.6
            ),
            ContentNode(
                id="data_structures",
                title="Data Structures",
                type="tutorial",
                difficulty_level=0.7,
                estimated_duration=180,
                prerequisites=["python_basics", "functions"],
                topics=["python", "data_structures", "algorithms"],
                engagement_potential=0.5
            )
        ]
        
        learner_profile = {
            "skill_profile": {"current_level": "beginner"},
            "cognitive_profile": {"learning_style": "visual"},
            "interests_profile": {"primary_interests": ["python", "programming"]}
        }
        
        # Test path planning
        specification = {
            "learner_profile": learner_profile,
            "content_nodes": [node.dict() for node in content_nodes],
            "learning_goals": ["Learn Python programming", "Understand OOP concepts"],
            "time_constraint": 300,  # 5 hours
            "pacing_strategy": "standard"
        }
        
        message = AgentMessage(
            sender="orchestrator",
            receiver=agent.name,
            content={
                "action": "plan_learning_path",
                "specification": specification,
                "optimization_method": "hybrid"
            },
            message_type=MessageType.REQUEST
        )
        
        response = await agent.act(message)
        print("Path planned:", json.dumps(response.content, indent=2, default=str))
        
        # Get performance report
        print("\nPerformance Report:")
        print(json.dumps(agent.get_performance_report(), indent=2, default=str))
    
    # Run test
    asyncio.run(test_path_planning())