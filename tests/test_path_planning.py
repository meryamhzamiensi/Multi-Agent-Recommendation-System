"""
Comprehensive Test Suite for Path Planning Agent
Meryam Hzami - M2-SS-IOT
"""
import pytest
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, AsyncMock, patch, MagicMock
import networkx as nx
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.path_planning_agent import (
    PathPlanningAgent,
    PathOptimizationMethod,
    PathMetric,
    LearningPacing,
    ContentNode,
    AgentMessage,
    MessageType,
    LearningPathSpecification,
    LearningPathResult,
    PathMetrics
)
from agents.base_agent import BaseAgent


class TestPathPlanningAgent:
    """Test suite for Path Planning Agent"""
    
    @pytest.fixture
    def agent(self):
        """Create a PathPlanningAgent instance for testing"""
        return PathPlanningAgent()
    
    @pytest.fixture
    def sample_content_nodes(self):
        """Sample content nodes for testing"""
        return [
            ContentNode(
                id="intro_python",
                title="Introduction to Python",
                type="tutorial",
                difficulty_level=0.2,
                estimated_duration=90,
                prerequisites=[],
                learning_objectives=["Learn basic Python syntax", "Write simple programs"],
                topics=["python", "programming", "basics"],
                format_type="interactive",
                engagement_potential=0.85,
                knowledge_contribution={"python": 0.8, "programming": 0.7}
            ),
            ContentNode(
                id="python_functions",
                title="Python Functions",
                type="tutorial",
                difficulty_level=0.4,
                estimated_duration=120,
                prerequisites=["intro_python"],
                learning_objectives=["Define and use functions", "Understand parameters"],
                topics=["python", "functions", "programming"],
                format_type="video",
                engagement_potential=0.75,
                knowledge_contribution={"python": 0.9, "functions": 0.8}
            ),
            ContentNode(
                id="oop_python",
                title="Object-Oriented Programming in Python",
                type="tutorial",
                difficulty_level=0.6,
                estimated_duration=150,
                prerequisites=["intro_python", "python_functions"],
                learning_objectives=["Understand classes and objects", "Implement inheritance"],
                topics=["python", "oop", "programming"],
                format_type="interactive",
                engagement_potential=0.65,
                knowledge_contribution={"python": 0.95, "oop": 0.85}
            ),
            ContentNode(
                id="data_structures",
                title="Data Structures in Python",
                type="tutorial",
                difficulty_level=0.7,
                estimated_duration=180,
                prerequisites=["intro_python", "python_functions"],
                learning_objectives=["Understand lists, tuples, dictionaries", "Choose appropriate data structures"],
                topics=["python", "data_structures", "algorithms"],
                format_type="text",
                engagement_potential=0.6,
                knowledge_contribution={"python": 0.9, "data_structures": 0.8}
            ),
            ContentNode(
                id="algorithms_basics",
                title="Basic Algorithms",
                type="tutorial",
                difficulty_level=0.5,
                estimated_duration=135,
                prerequisites=["intro_python"],
                learning_objectives=["Understand algorithm complexity", "Implement basic algorithms"],
                topics=["algorithms", "programming", "complexity"],
                format_type="interactive",
                engagement_potential=0.7,
                knowledge_contribution={"algorithms": 0.75, "programming": 0.6}
            )
        ]
    
    @pytest.fixture
    def sample_learner_profile(self):
        """Sample learner profile for testing"""
        return {
            "learner_id": "test_learner_001",
            "cognitive_profile": {
                "learning_style": "visual",
                "cognitive_style": "analytical",
                "attention_span": "high",
                "memory_retention": 0.7
            },
            "skill_profile": {
                "current_level": "intermediate",
                "confidence_score": 0.65,
                "knowledge_gaps": ["advanced_algorithms", "design_patterns"],
                "strengths": ["python_basics", "functions", "oop"]
            },
            "behavioral_profile": {
                "engagement_level": "high",
                "motivation_level": "medium",
                "consistency_score": 0.75,
                "preferred_learning_times": ["morning", "evening"],
                "preferred_pacing": "standard"
            },
            "interests_profile": {
                "primary_interests": ["python", "machine_learning", "data_science"],
                "secondary_interests": ["web_development", "algorithms"],
                "interest_intensity": {
                    "python": 0.9,
                    "machine_learning": 0.8,
                    "data_science": 0.7
                }
            },
            "performance_metrics": {
                "avg_score": 0.72,
                "completion_rate": 0.85,
                "avg_duration": 45.5,
                "consistency_score": 0.68
            },
            "constraints": {
                "available_time_per_day": 120,
                "preferred_difficulty": "moderate",
                "max_session_duration": 90
            },
            "learning_objectives": [
                "Become proficient in Python",
                "Learn data science fundamentals",
                "Build machine learning projects"
            ]
        }
    
    @pytest.fixture
    def sample_path_specification(self, sample_learner_profile, sample_content_nodes):
        """Sample path specification"""
        return {
            "learner_profile": sample_learner_profile,
            "content_nodes": [node.dict() for node in sample_content_nodes],
            "learning_goals": [
                "Master Python programming",
                "Understand data structures",
                "Learn basic algorithms"
            ],
            "time_constraint": 480,  # 8 hours
            "pacing_strategy": LearningPacing.STANDARD,
            "optimization_priority": [
                PathMetric.KNOWLEDGE_GAIN,
                PathMetric.COMPLETION_TIME,
                PathMetric.ENGAGEMENT
            ]
        }
    
    @pytest.fixture
    def sample_message(self):
        """Create a sample AgentMessage"""
        return AgentMessage(
            sender="orchestrator",
            receiver="path_planner",
            content={
                "action": "plan_learning_path",
                "specification": {},
                "optimization_method": "hybrid"
            },
            message_type=MessageType.REQUEST,
            timestamp=datetime.now()
        )
    
    # ========== BASIC TESTS ==========
    
    def test_agent_initialization(self, agent):
        """Test agent initialization"""
        assert agent.name == "path_planner"
        assert "graph_based_pathfinding" in agent.capabilities
        assert "multi_objective_optimization" in agent.capabilities
        assert agent.status.value == "idle"
        assert isinstance(agent.content_graph, nx.DiGraph)
        assert isinstance(agent.knowledge_graph, nx.Graph)
        assert len(agent.heuristic_weights) == 5
        assert agent.paths_generated == 0
    
    def test_agent_string_representation(self, agent):
        """Test string representation"""
        assert "PathPlanningAgent" in str(agent)
        assert agent.name in str(agent)
    
    def test_agent_memory_operations(self, agent):
        """Test memory save and retrieve"""
        # Save to memory
        agent.save_to_memory("test_path", {"nodes": [1, 2, 3]})
        
        # Retrieve from memory
        value = agent.get_from_memory("test_path")
        assert value == {"nodes": [1, 2, 3]}
        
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
    
    # ========== PATH PLANNING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_plan_comprehensive_learning_path(self, agent, sample_path_specification):
        """Test comprehensive learning path planning"""
        result = await agent.plan_comprehensive_learning_path(
            specification=sample_path_specification,
            optimization_method=PathOptimizationMethod.HYBRID,
            generate_alternatives=True,
            max_alternatives=2
        )
        
        assert result["status"] == "success"
        assert "path_id" in result
        assert "result" in result
        assert "optimization_details" in result
        
        # Check result structure
        path_result = result["result"]
        assert "path_id" in path_result
        assert "sequence" in path_result
        assert "total_duration" in path_result
        assert "path_metrics" in path_result
        assert "alternative_paths" in path_result
        assert "reasoning" in path_result
        
        # Check metrics
        metrics = path_result["path_metrics"]
        assert "completion_time" in metrics
        assert "knowledge_gain_score" in metrics
        assert "engagement_score" in metrics
        assert "cognitive_load_score" in metrics
        assert "personalization_score" in metrics
        
        # Check sequence
        sequence = path_result["sequence"]
        assert len(sequence) > 0
        for node in sequence:
            assert "id" in node
            assert "title" in node
            assert "estimated_duration" in node
        
        # Check alternatives
        alternatives = path_result["alternative_paths"]
        assert isinstance(alternatives, list)
        assert len(alternatives) <= 2
    
    @pytest.mark.asyncio
    async def test_plan_with_topological_sort(self, agent, sample_path_specification):
        """Test path planning with topological sort"""
        result = await agent.plan_comprehensive_learning_path(
            specification=sample_path_specification,
            optimization_method=PathOptimizationMethod.TOPOLOGICAL_SORT,
            generate_alternatives=False
        )
        
        assert result["status"] == "success"
        assert result["optimization_details"]["method"] == "topological_sort"
        
        path_result = result["result"]
        sequence = path_result["sequence"]
        
        # Verify topological order (prerequisites come before)
        node_positions = {node["id"]: i for i, node in enumerate(sequence)}
        
        for node in sequence:
            for prereq in node.get("prerequisites", []):
                if prereq in node_positions:
                    assert node_positions[prereq] < node_positions[node["id"]]
    
    @pytest.mark.asyncio
    async def test_plan_with_shortest_path(self, agent, sample_path_specification):
        """Test path planning with shortest path algorithm"""
        result = await agent.plan_comprehensive_learning_path(
            specification=sample_path_specification,
            optimization_method=PathOptimizationMethod.SHORTEST_PATH,
            generate_alternatives=False
        )
        
        assert result["status"] == "success"
        assert result["optimization_details"]["method"] == "shortest_path"
        
        # Verify path exists
        path_result = result["result"]
        assert len(path_result["sequence"]) > 0
    
    @pytest.mark.asyncio
    async def test_plan_with_time_constraint(self, agent, sample_path_specification):
        """Test path planning with time constraint"""
        # Set very short time constraint
        spec = sample_path_specification.copy()
        spec["time_constraint"] = 60  # 1 hour
        
        result = await agent.plan_comprehensive_learning_path(
            specification=spec,
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        assert result["status"] == "success"
        
        path_result = result["result"]
        total_duration = path_result["total_duration"]
        
        # Should respect time constraint (allow some flexibility)
        assert total_duration <= spec["time_constraint"] * 1.2  # 20% flexibility
    
    @pytest.mark.asyncio
    async def test_plan_with_different_pacing(self, agent, sample_path_specification):
        """Test path planning with different pacing strategies"""
        pacing_strategies = [
            LearningPacing.ACCELERATED,
            LearningPacing.STANDARD,
            LearningPacing.COMPREHENSIVE,
            LearningPacing.ADAPTIVE
        ]
        
        for pacing in pacing_strategies:
            spec = sample_path_specification.copy()
            spec["pacing_strategy"] = pacing
            
            result = await agent.plan_comprehensive_learning_path(
                specification=spec,
                optimization_method=PathOptimizationMethod.HYBRID
            )
            
            assert result["status"] == "success"
            path_result = result["result"]
            assert len(path_result["sequence"]) > 0
    
    @pytest.mark.asyncio
    async def test_plan_with_empty_content(self, agent, sample_learner_profile):
        """Test path planning with empty content"""
        specification = {
            "learner_profile": sample_learner_profile,
            "content_nodes": [],
            "learning_goals": ["Learn something"],
            "time_constraint": 120
        }
        
        result = await agent.plan_comprehensive_learning_path(
            specification=specification,
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        # Should handle gracefully
        assert result["status"] in ["success", "error"]
    
    # ========== PATH OPTIMIZATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_optimize_existing_path(self, agent, sample_content_nodes, sample_learner_profile):
        """Test optimization of existing path"""
        existing_path = [node.dict() for node in sample_content_nodes[:3]]
        
        result = await agent.optimize_existing_path(
            existing_path=existing_path,
            learner_profile=sample_learner_profile,
            optimization_criteria={
                "minimize_duration": True,
                "maximize_engagement": True
            }
        )
        
        assert result["status"] == "success"
        assert "optimized_path" in result
        assert "improvement_metrics" in result
        assert "optimization_applied" in result
        assert "before_after_comparison" in result
        
        # Check optimized path
        optimized = result["optimized_path"]
        assert len(optimized) == len(existing_path)  # Should have same number of nodes
        
        # Check improvement metrics
        metrics = result["improvement_metrics"]
        assert "duration_improvement" in metrics
        assert "engagement_improvement" in metrics
    
    @pytest.mark.asyncio
    async def test_optimize_with_prerequisite_violations(self, agent, sample_content_nodes, sample_learner_profile):
        """Test optimization with prerequisite violations"""
        # Create path that violates prerequisites (oop before functions)
        existing_path = [
            sample_content_nodes[0].dict(),  # intro_python
            sample_content_nodes[2].dict(),  # oop_python (should come after functions)
            sample_content_nodes[1].dict()   # python_functions
        ]
        
        result = await agent.optimize_existing_path(
            existing_path=existing_path,
            learner_profile=sample_learner_profile,
            optimization_criteria={"fix_prerequisites": True}
        )
        
        assert result["status"] == "success"
        
        # Check if prerequisites were fixed
        optimized = result["optimized_path"]
        node_positions = {node["id"]: i for i, node in enumerate(optimized)}
        
        # oop should come after functions
        assert node_positions["python_functions"] < node_positions["oop_python"]
    
    # ========== KNOWLEDGE GAP ANALYSIS TESTS ==========
    
    @pytest.mark.asyncio
    async def test_analyze_knowledge_gaps(self, agent, sample_learner_profile, sample_content_nodes):
        """Test knowledge gap analysis"""
        target_knowledge = ["advanced_python", "machine_learning", "deep_learning"]
        
        result = await agent.analyze_knowledge_gaps(
            learner_profile=sample_learner_profile,
            content_nodes=[node.dict() for node in sample_content_nodes],
            target_knowledge=target_knowledge
        )
        
        assert result["status"] == "success"
        assert "gap_analysis" in result
        assert "bridging_recommendations" in result
        assert "learning_plan" in result
        assert "gap_metrics" in result
        
        # Check gap analysis
        gap_analysis = result["gap_analysis"]
        assert "current_knowledge_state" in gap_analysis
        assert "target_knowledge_state" in gap_analysis
        assert "identified_gaps" in gap_analysis
        
        # Check bridging recommendations
        bridging = result["bridging_recommendations"]
        assert isinstance(bridging, list)
    
    @pytest.mark.asyncio
    async def test_analyze_knowledge_gaps_empty_target(self, agent, sample_learner_profile, sample_content_nodes):
        """Test knowledge gap analysis with empty target"""
        result = await agent.analyze_knowledge_gaps(
            learner_profile=sample_learner_profile,
            content_nodes=[node.dict() for node in sample_content_nodes],
            target_knowledge=[]
        )
        
        assert result["status"] == "success"
        # Should handle empty target gracefully
    
    # ========== ALTERNATIVE PATHS TESTS ==========
    
    @pytest.mark.asyncio
    async def test_generate_alternative_paths(self, agent, sample_content_nodes, sample_learner_profile):
        """Test generation of alternative paths"""
        optimal_path = [node.dict() for node in sample_content_nodes[:3]]
        
        result = await agent.generate_alternative_paths(
            optimal_path=optimal_path,
            learner_profile=sample_learner_profile,
            max_alternatives=2,
            diversity_factor=0.7
        )
        
        assert result["status"] == "success"
        assert "optimal_path" in result
        assert "alternative_paths" in result
        assert "path_comparison" in result
        assert "recommendations" in result
        assert "diversity_scores" in result
        
        # Check alternatives
        alternatives = result["alternative_paths"]
        assert isinstance(alternatives, list)
        assert len(alternatives) <= 2
        
        # Check diversity scores
        diversity_scores = result["diversity_scores"]
        assert isinstance(diversity_scores, list)
        assert len(diversity_scores) == len(alternatives)
        assert all(0 <= score <= 1 for score in diversity_scores)
    
    # ========== PATH ADAPTATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_adapt_path_to_progress(self, agent, sample_content_nodes):
        """Test path adaptation based on progress"""
        current_path = [node.dict() for node in sample_content_nodes[:3]]
        
        learner_progress = {
            "completed_nodes": ["intro_python"],
            "scores": {"intro_python": 0.85},
            "time_spent": {"intro_python": 95},
            "confidence_changes": {"python": 0.1}
        }
        
        performance_data = {
            "overall_progress": 0.33,
            "average_score": 0.85,
            "time_efficiency": 0.9,
            "engagement_level": 0.8
        }
        
        result = await agent.adapt_path_to_progress(
            current_path=current_path,
            learner_progress=learner_progress,
            performance_data=performance_data,
            adaptation_strategy="progressive"
        )
        
        assert result["status"] == "success"
        assert "adaptation_applied" in result
        assert "original_path" in result
        assert "adapted_path" in result
        assert "adaptation_reasoning" in result
        assert "progress_assessment" in result
        
        # Check adapted path
        adapted_path = result["adapted_path"]
        assert isinstance(adapted_path, list)
        assert len(adapted_path) <= len(current_path)  # May be shorter after adaptation
    
    @pytest.mark.asyncio
    async def test_adapt_path_no_adaptation_needed(self, agent, sample_content_nodes):
        """Test path adaptation when no adaptation is needed"""
        current_path = [node.dict() for node in sample_content_nodes[:2]]
        
        learner_progress = {
            "completed_nodes": [],
            "scores": {},
            "time_spent": {},
            "confidence_changes": {}
        }
        
        performance_data = {
            "overall_progress": 0.0,
            "average_score": 0.0,
            "time_efficiency": 0.0,
            "engagement_level": 0.0
        }
        
        result = await agent.adapt_path_to_progress(
            current_path=current_path,
            learner_progress=learner_progress,
            performance_data=performance_data,
            adaptation_strategy="progressive"
        )
        
        assert result["status"] == "success"
        assert result.get("message") == "No adaptation needed at this time"
    
    # ========== PATH QUALITY ASSESSMENT TESTS ==========
    
    @pytest.mark.asyncio
    async def test_assess_path_quality(self, agent, sample_content_nodes, sample_learner_profile):
        """Test path quality assessment"""
        learning_path = [node.dict() for node in sample_content_nodes[:3]]
        
        result = await agent.assess_path_quality(
            learning_path=learning_path,
            learner_profile=sample_learner_profile,
            quality_criteria={
                "pedagogical_soundness": True,
                "personalization_fit": True,
                "cognitive_load_balance": True,
                "engagement_potential": False  # Skip for faster test
            }
        )
        
        assert result["status"] == "success"
        assert "assessment_results" in result
        assert "overall_quality_score" in result
        assert "quality_level" in result
        assert "recommendations" in result
        assert "strengths" in result
        assert "weaknesses" in result
        
        # Check assessment results
        assessments = result["assessment_results"]
        assert "pedagogical_soundness" in assessments
        assert "personalization_fit" in assessments
        assert "cognitive_load_balance" in assessments
        
        # Check overall score
        score = result["overall_quality_score"]
        assert 0 <= score <= 1
    
    @pytest.mark.asyncio
    async def test_assess_path_quality_comprehensive(self, agent, sample_content_nodes, sample_learner_profile):
        """Test comprehensive path quality assessment"""
        learning_path = [node.dict() for node in sample_content_nodes]
        
        result = await agent.assess_path_quality(
            learning_path=learning_path,
            learner_profile=sample_learner_profile
            # Use default criteria
        )
        
        assert result["status"] == "success"
        assert len(result["assessment_results"]) >= 4  # Should have multiple assessments
    
    # ========== MULTI-GOAL PATH PLANNING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_plan_multi_goal_path(self, agent, sample_learner_profile, sample_content_nodes):
        """Test multi-goal path planning"""
        learning_goals = [
            {"id": "goal1", "description": "Learn Python basics", "priority": 0.8},
            {"id": "goal2", "description": "Understand data structures", "priority": 0.6},
            {"id": "goal3", "description": "Learn algorithms", "priority": 0.4}
        ]
        
        result = await agent.plan_multi_goal_path(
            learner_profile=sample_learner_profile,
            content_nodes=[node.dict() for node in sample_content_nodes],
            learning_goals=learning_goals,
            goal_priorities=[0.8, 0.6, 0.4]
        )
        
        assert result["status"] == "success"
        assert "multi_goal_path" in result
        assert "goal_achievement" in result
        assert "pareto_front_size" in result
        assert "goal_coverage" in result
        assert "tradeoff_analysis" in result
        
        # Check goal achievement
        achievement = result["goal_achievement"]
        assert isinstance(achievement, dict)
        assert len(achievement) == len(learning_goals)
    
    # ========== BATCH PLANNING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_batch_plan_paths(self, agent, sample_path_specification):
        """Test batch path planning"""
        specifications = [sample_path_specification] * 3  # Three identical specs
        
        result = await agent.batch_plan_paths(
            specifications=specifications,
            batch_size=2
        )
        
        assert result["status"] == "success"
        assert "batch_id" in result
        assert "results" in result
        assert "statistics" in result
        
        # Check results
        results = result["results"]
        assert len(results) == 3
        
        # Check statistics
        stats = result["statistics"]
        assert stats["total"] == 3
        assert stats["successful"] >= 0
        assert stats["failed"] >= 0
        assert 0 <= stats["success_rate"] <= 1
    
    # ========== VISUALIZATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_visualize_learning_path(self, agent, sample_content_nodes):
        """Test learning path visualization"""
        learning_path = [node.dict() for node in sample_content_nodes[:3]]
        
        visualization_types = ["interactive", "timeline", "graph", "radar", "gantt"]
        
        for viz_type in visualization_types:
            result = await agent.visualize_learning_path(
                learning_path=learning_path,
                visualization_type=viz_type
            )
            
            assert result["status"] == "success"
            assert result["visualization_type"] == viz_type
            assert "data" in result
            assert "metadata" in result
    
    # ========== PERFORMANCE METRICS TESTS ==========
    
    @pytest.mark.asyncio
    async def test_get_path_performance_metrics(self, agent):
        """Test path performance metrics"""
        # Create mock path history
        path_history = [
            {
                "path_id": f"path_{i}",
                "generated_at": datetime.now().isoformat(),
                "specification": {"learning_goals": ["goal1"]},
                "result": {
                    "total_duration": 180,
                    "sequence_length": 5,
                    "metrics": {"score": 0.8}
                }
            }
            for i in range(5)
        ]
        
        result = await agent.get_path_performance_metrics(
            path_history=path_history,
            time_window_days=7
        )
        
        assert result["status"] == "success"
        assert "performance_metrics" in result
        assert "insights" in result
        assert "trends" in result
        assert "summary" in result
        
        # Check summary
        summary = result["summary"]
        assert summary["total_paths_analyzed"] == 5
        assert summary["time_window_days"] == 7
    
    @pytest.mark.asyncio
    async def test_get_performance_metrics_empty(self, agent):
        """Test performance metrics with empty history"""
        result = await agent.get_path_performance_metrics(
            path_history=[],
            time_window_days=30
        )
        
        assert result["status"] == "success"
        assert "message" in result
        assert "time_window_days" in result
    
    # ========== ERROR HANDLING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_error_handling_invalid_specification(self, agent):
        """Test error handling with invalid specification"""
        result = await agent.plan_comprehensive_learning_path(
            specification={"invalid": "data"},
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        # Should handle errors gracefully
        assert result is not None
        assert "status" in result
    
    @pytest.mark.asyncio
    async def test_error_handling_missing_prerequisites(self, agent, sample_learner_profile):
        """Test with content having missing prerequisites"""
        content_with_missing_prereq = [
            ContentNode(
                id="advanced_topic",
                title="Advanced Topic",
                type="tutorial",
                difficulty_level=0.8,
                estimated_duration=120,
                prerequisites=["non_existent_prerequisite"],  # Doesn't exist
                topics=["advanced"],
                engagement_potential=0.6
            ).dict()
        ]
        
        specification = {
            "learner_profile": sample_learner_profile,
            "content_nodes": content_with_missing_prereq,
            "learning_goals": ["Learn advanced topic"],
            "time_constraint": 120
        }
        
        result = await agent.plan_comprehensive_learning_path(
            specification=specification,
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        # Should handle gracefully
        assert result["status"] in ["success", "error"]
    
    # ========== PERFORMANCE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_performance_multiple_paths(self, agent, sample_path_specification):
        """Test performance of planning multiple paths"""
        import time
        
        start_time = time.time()
        
        # Plan 3 paths
        for i in range(3):
            spec = sample_path_specification.copy()
            spec["learning_goals"] = [f"Goal {i}"]
            
            result = await agent.plan_comprehensive_learning_path(
                specification=spec,
                optimization_method=PathOptimizationMethod.HYBRID,
                generate_alternatives=False
            )
            assert result["status"] == "success"
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"\nPlanned 3 paths in {execution_time:.2f} seconds")
        
        # Should complete in reasonable time
        assert execution_time < 10.0  # 10 seconds maximum
    
    @pytest.mark.asyncio
    async def test_memory_usage_tracking(self, agent, sample_path_specification):
        """Test memory usage tracking"""
        initial_memory_count = len(agent.memory)
        
        # Plan some paths to store in memory
        for i in range(3):
            spec = sample_path_specification.copy()
            spec["learning_goals"] = [f"Test Goal {i}"]
            
            await agent.plan_comprehensive_learning_path(
                specification=spec,
                optimization_method=PathOptimizationMethod.HYBRID,
                generate_alternatives=False
            )
        
        # Check memory increased
        assert len(agent.memory) >= initial_memory_count + 3
        
        # Clear memory with pattern
        agent.clear_memory(pattern="path_")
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
            content={"action": "assess_path_quality", "learning_path": []},
            message_type=MessageType.REQUEST
        )
        
        agent.add_message_to_history(message)
        recent_messages = agent.get_recent_messages(1)
        assert len(recent_messages) == 1
        assert recent_messages[0]["message"] == message
    
    @pytest.mark.asyncio
    async def test_performance_report_generation(self, agent, sample_path_specification):
        """Test performance report generation"""
        # Plan some paths to have metrics
        await agent.plan_comprehensive_learning_path(
            specification=sample_path_specification,
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        # Get performance report
        report = agent.get_performance_report()
        
        assert report is not None
        assert "agent_name" in report
        assert "role" in report
        assert "status" in report
        assert "messages_processed" in report
        assert "path_planning_metrics" in report
        
        # Check path planning metrics
        planning_metrics = report["path_planning_metrics"]
        assert "paths_generated" in planning_metrics
        assert "avg_optimization_time" in planning_metrics
        assert "cache_hit_rate" in planning_metrics
        assert "graph_statistics" in planning_metrics
        
        # Should have generated at least 1 path
        assert planning_metrics["paths_generated"] >= 1
    
    # ========== EDGE CASE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_empty_learner_profile(self, agent, sample_content_nodes):
        """Test with empty learner profile"""
        specification = {
            "learner_profile": {},  # Empty profile
            "content_nodes": [node.dict() for node in sample_content_nodes],
            "learning_goals": ["Learn something"],
            "time_constraint": 120
        }
        
        result = await agent.plan_comprehensive_learning_path(
            specification=specification,
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        # Should handle gracefully
        assert result["status"] == "success"
        path_result = result["result"]
        assert len(path_result["sequence"]) > 0
    
    @pytest.mark.asyncio
    async def test_single_content_node(self, agent, sample_learner_profile):
        """Test with only one content node"""
        single_node = ContentNode(
            id="single_node",
            title="Single Node",
            type="tutorial",
            difficulty_level=0.5,
            estimated_duration=60,
            prerequisites=[],
            topics=["test"],
            engagement_potential=0.7
        )
        
        specification = {
            "learner_profile": sample_learner_profile,
            "content_nodes": [single_node.dict()],
            "learning_goals": ["Learn from single node"],
            "time_constraint": 60
        }
        
        result = await agent.plan_comprehensive_learning_path(
            specification=specification,
            optimization_method=PathOptimizationMethod.HYBRID
        )
        
        assert result["status"] == "success"
        path_result = result["result"]
        assert len(path_result["sequence"]) == 1
        assert path_result["sequence"][0]["id"] == "single_node"
    
    @pytest.mark.asyncio
    async def test_large_content_set(self, agent, sample_learner_profile):
        """Test with large content set"""
        # Create many content nodes
        large_content = []
        for i in range(20):
            node = ContentNode(
                id=f"node_{i}",
                title=f"Content Node {i}",
                type="tutorial",
                difficulty_level=i * 0.05,
                estimated_duration=30 + i * 5,
                prerequisites=[f"node_{j}" for j in range(max(0, i-3), i)],
                topics=[f"topic_{i % 5}"],
                engagement_potential=0.5 + (i % 10) * 0.05
            )
            large_content.append(node)
        
        specification = {
            "learner_profile": sample_learner_profile,
            "content_nodes": [node.dict() for node in large_content],
            "learning_goals": ["Learn multiple topics"],
            "time_constraint": 600  # 10 hours
        }
        
        result = await agent.plan_comprehensive_learning_path(
            specification=specification,
            optimization_method=PathOptimizationMethod.HYBRID,
            generate_alternatives=False  # Skip for performance
        )
        
        assert result["status"] == "success"
        path_result = result["result"]
        assert len(path_result["sequence"]) > 0
        assert len(path_result["sequence"]) <= len(large_content)
    
    # ========== MOCK TESTING ==========
    
    @pytest.mark.asyncio
    async def test_with_mocked_graph_operations(self, agent, sample_path_specification):
        """Test with mocked graph operations"""
        with patch('agents.path_planning_agent.nx') as mock_nx:
            # Mock graph operations
            mock_graph = MagicMock()
            mock_graph.number_of_nodes.return_value = 5
            mock_graph.number_of_edges.return_value = 4
            mock_nx.DiGraph.return_value = mock_graph
            mock_nx.topological_sort.return_value = ["node1", "node2", "node3"]
            
            result = await agent.plan_comprehensive_learning_path(
                specification=sample_path_specification,
                optimization_method=PathOptimizationMethod.TOPOLOGICAL_SORT
            )
            
            assert result["status"] == "success"
            mock_nx.topological_sort.assert_called()
    
    # ========== DATA VALIDATION TESTS ==========
    
    def test_content_node_validation(self):
        """Test ContentNode Pydantic model validation"""
        # Valid node
        valid_node = ContentNode(
            id="valid_id",
            title="Valid Title",
            type="tutorial",
            difficulty_level=0.5,
            estimated_duration=60,
            topics=["test"]
        )
        assert valid_node.id == "valid_id"
        assert valid_node.estimated_duration == 60
        
        # Invalid node (should raise validation error)
        with pytest.raises(Exception):
            ContentNode(
                id="",  # Empty ID
                title="",
                type="invalid",
                difficulty_level=1.5,  # Out of range
                estimated_duration=0,  # Too short
                topics=[]
            )
    
    def test_path_specification_validation(self, sample_learner_profile, sample_content_nodes):
        """Test LearningPathSpecification validation"""
        # Valid specification
        valid_spec = LearningPathSpecification(
            learner_profile=sample_learner_profile,
            content_nodes=[node.dict() for node in sample_content_nodes],
            learning_goals=["Learn Python"],
            time_constraint=120,
            pacing_strategy=LearningPacing.STANDARD,
            optimization_priority=[PathMetric.KNOWLEDGE_GAIN]
        )
        assert len(valid_spec.learning_goals) == 1
        assert valid_spec.pacing_strategy == LearningPacing.STANDARD
        
        # Invalid specification (should raise validation error)
        with pytest.raises(Exception):
            LearningPathSpecification(
                learner_profile={},
                content_nodes=[],
                learning_goals=[],  # Empty goals
                time_constraint=0,  # Invalid time
                pacing_strategy="invalid",  # Invalid pacing
                optimization_priority=["invalid"]  # Invalid metric
            )
    
    # ========== FINAL COMPREHENSIVE TEST ==========
    
    @pytest.mark.asyncio
    async def test_comprehensive_workflow(self, agent, sample_learner_profile, sample_content_nodes):
        """Test complete workflow from path planning to adaptation"""
        print("\n" + "="*60)
        print("COMPREHENSIVE PATH PLANNING WORKFLOW TEST")
        print("="*60)
        
        # 1. Plan comprehensive learning path
        print("1. Planning comprehensive learning path...")
        specification = {
            "learner_profile": sample_learner_profile,
            "content_nodes": [node.dict() for node in sample_content_nodes],
            "learning_goals": ["Master Python programming", "Understand data structures"],
            "time_constraint": 480,  # 8 hours
            "pacing_strategy": "standard",
            "optimization_priority": ["knowledge_gain", "completion_time"]
        }
        
        plan_result = await agent.plan_comprehensive_learning_path(
            specification=specification,
            optimization_method=PathOptimizationMethod.HYBRID,
            generate_alternatives=True,
            max_alternatives=2
        )
        assert plan_result["status"] == "success"
        
        path_id = plan_result["path_id"]
        print(f"   ✓ Path planned: {path_id}")
        print(f"   - Sequence length: {len(plan_result['result']['sequence'])}")
        print(f"   - Total duration: {plan_result['result']['total_duration']}min")
        
        # 2. Analyze knowledge gaps
        print("2. Analyzing knowledge gaps...")
        gap_result = await agent.analyze_knowledge_gaps(
            learner_profile=sample_learner_profile,
            content_nodes=[node.dict() for node in sample_content_nodes],
            target_knowledge=["advanced_python", "machine_learning", "deep_learning"]
        )
        assert gap_result["status"] == "success"
        print(f"   ✓ Gaps analyzed: {len(gap_result['gap_analysis']['identified_gaps'])} gaps identified")
        
        # 3. Generate alternative paths
        print("3. Generating alternative paths...")
        optimal_path = plan_result["result"]["sequence"]
        alternative_result = await agent.generate_alternative_paths(
            optimal_path=optimal_path,
            learner_profile=sample_learner_profile,
            max_alternatives=2,
            diversity_factor=0.7
        )
        assert alternative_result["status"] == "success"
        print(f"   ✓ Alternatives generated: {len(alternative_result['alternative_paths'])}")
        
        # 4. Assess path quality
        print("4. Assessing path quality...")
        quality_result = await agent.assess_path_quality(
            learning_path=optimal_path,
            learner_profile=sample_learner_profile,
            quality_criteria={
                "pedagogical_soundness": True,
                "personalization_fit": True
            }
        )
        assert quality_result["status"] == "success"
        print(f"   ✓ Quality assessed: {quality_result['overall_quality_score']:.2f}/1.0")
        
        # 5. Adapt path based on progress
        print("5. Adapting path based on progress...")
        progress_data = {
            "completed_nodes": ["intro_python"],
            "scores": {"intro_python": 0.85},
            "time_spent": {"intro_python": 95},
            "confidence_changes": {"python": 0.1}
        }
        
        performance_data = {
            "overall_progress": 0.2,
            "average_score": 0.85,
            "time_efficiency": 0.9,
            "engagement_level": 0.8
        }
        
        adaptation_result = await agent.adapt_path_to_progress(
            current_path=optimal_path,
            learner_progress=progress_data,
            performance_data=performance_data,
            adaptation_strategy="progressive"
        )
        assert adaptation_result["status"] == "success"
        print(f"   ✓ Path adapted: {adaptation_result['adaptation_applied']}")
        
        # 6. Visualize learning path
        print("6. Visualizing learning path...")
        visualization_result = await agent.visualize_learning_path(
            learning_path=optimal_path,
            visualization_type="timeline"
        )
        assert visualization_result["status"] == "success"
        print(f"   ✓ Visualization generated: {visualization_result['visualization_type']}")
        
        # 7. Get performance report
        print("7. Getting performance report...")
        performance_report = agent.get_performance_report()
        assert performance_report is not None
        print(f"   ✓ Performance report generated")
        print(f"   - Paths generated: {performance_report['path_planning_metrics']['paths_generated']}")
        print(f"   - Avg optimization time: {performance_report['path_planning_metrics']['avg_optimization_time']:.2f}s")
        
        print("\n✅ All workflow steps completed successfully!")
        print("="*60)


# ========== TEST RUNNER ==========
if __name__ == "__main__":
    """Run tests directly"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Path Planning Agent tests")
    parser.add_argument("--test", type=str, help="Specific test to run")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--performance", action="store_true", help="Run performance tests")
    
    args = parser.parse_args()
    
    # Create test instance
    test_instance = TestPathPlanningAgent()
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
        
        asyncio.run(test_instance.test_performance_multiple_paths(agent, test_instance.sample_path_specification()))
        asyncio.run(test_instance.test_large_content_set(agent, test_instance.sample_learner_profile()))
        
    else:
        # Run all tests
        print("\n" + "="*60)
        print("RUNNING ALL PATH PLANNING AGENT TESTS")
        print("="*60)
        
        # Run pytest programmatically
        pytest.main([
            __file__,
            "-v" if args.verbose else "",
            "--tb=short",
            "-x"  # Stop on first failure
        ])