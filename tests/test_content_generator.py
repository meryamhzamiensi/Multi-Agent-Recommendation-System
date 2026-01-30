"""
Comprehensive Test Suite for Content Generator Agent
Meriem Sakka - M2-SS-AIS
"""
import pytest
import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, AsyncMock, patch, MagicMock

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.content_generator_agent import (
    ContentGeneratorAgent,
    ContentType,
    DifficultyLevel,
    QuestionType,
    AgentMessage,
    MessageType,
    ContentSpecification
)
from agents.base_agent import BaseAgent


class TestContentGeneratorAgent:
    """Test suite for Content Generator Agent"""
    
    @pytest.fixture
    def agent(self):
        """Create a ContentGeneratorAgent instance for testing"""
        return ContentGeneratorAgent()
    
    @pytest.fixture
    def sample_learner_profile(self):
        """Sample learner profile for testing"""
        return {
            "learner_id": "test_student_001",
            "cognitive_profile": {
                "learning_style": "visual",
                "cognitive_style": "analytical",
                "attention_span": "medium",
                "memory_retention": 0.7
            },
            "skill_profile": {
                "current_level": "intermediate",
                "confidence_score": 0.65,
                "knowledge_gaps": ["advanced_concepts"],
                "strengths": ["basic_concepts", "problem_solving"]
            },
            "behavioral_profile": {
                "engagement_level": "high",
                "motivation_level": "medium",
                "consistency_score": 0.75,
                "preferred_learning_times": ["morning", "evening"]
            },
            "interests_profile": {
                "primary_interests": ["machine_learning", "data_science", "python"],
                "secondary_interests": ["mathematics", "statistics"],
                "interest_intensity": {
                    "machine_learning": 0.9,
                    "data_science": 0.8,
                    "python": 0.7
                }
            },
            "performance_metrics": {
                "avg_score": 0.72,
                "completion_rate": 0.85,
                "avg_duration": 45.5,
                "consistency_score": 0.68
            }
        }
    
    @pytest.fixture
    def sample_content_spec(self):
        """Sample content specification"""
        return {
            "topic": "Neural Networks",
            "learning_objectives": [
                "Understand basic neural network architecture",
                "Implement a simple neural network",
                "Evaluate neural network performance"
            ],
            "target_audience": {
                "skill_level": "intermediate",
                "prerequisites": ["python", "linear_algebra", "calculus"]
            },
            "difficulty": "apply",
            "content_type": "comprehensive",
            "estimated_duration": 120,
            "prerequisites": ["Python basics", "Linear algebra"],
            "key_concepts": ["neurons", "layers", "activation_functions", "backpropagation"],
            "assessment_criteria": {
                "knowledge": 0.4,
                "application": 0.4,
                "analysis": 0.2
            },
            "style_adaptations": {
                "visual": "include_diagrams",
                "auditory": "audio_explanations",
                "kinesthetic": "interactive_simulations"
            }
        }
    
    @pytest.fixture
    def sample_message(self):
        """Create a sample AgentMessage"""
        return AgentMessage(
            sender="orchestrator",
            receiver="content_generator",
            content={
                "action": "generate_quiz",
                "topic": "Test Topic",
                "learner_profile": {},
                "difficulty": "apply"
            },
            message_type=MessageType.REQUEST,
            timestamp=datetime.now()
        )
    
    # ========== BASIC TESTS ==========
    
    def test_agent_initialization(self, agent):
        """Test agent initialization"""
        assert agent.name == "content_generator"
        assert "quiz_generation" in agent.capabilities
        assert "explanation_creation" in agent.capabilities
        assert agent.status.value == "idle"
        assert isinstance(agent.memory, dict)
        assert len(agent.message_history) == 0
    
    def test_agent_string_representation(self, agent):
        """Test string representation"""
        assert "ContentGeneratorAgent" in str(agent)
        assert agent.name in str(agent)
    
    def test_agent_memory_operations(self, agent):
        """Test memory save and retrieve"""
        # Save to memory
        agent.save_to_memory("test_key", "test_value")
        
        # Retrieve from memory
        value = agent.get_from_memory("test_key")
        assert value == "test_value"
        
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
    
    # ========== CONTENT GENERATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_generate_comprehensive_content(self, agent, sample_content_spec, sample_learner_profile):
        """Test comprehensive content generation"""
        with patch.object(agent, '_generate_content_components', new_callable=AsyncMock) as mock_generate:
            mock_generate.return_value = [{"type": "explanation"}, {"type": "exercise"}]
            
            result = await agent.generate_comprehensive_content(
                specification=sample_content_spec,
                learner_profile=sample_learner_profile,
                context={"course": "AI Fundamentals"}
            )
            
            assert result["status"] == "success"
            assert "content_id" in result
            assert "module" in result
            assert "metrics" in result
            assert "adaptations_applied" in result
            
            # Check metrics
            metrics = result["metrics"]
            assert hasattr(metrics, 'readability_score')
            assert hasattr(metrics, 'cognitive_load')
            assert hasattr(metrics, 'estimated_time')
            
            # Check module structure
            module = result["module"]
            assert "module_id" in module
            assert "components" in module
            assert len(module["components"]) == 2
    
    @pytest.mark.asyncio
    async def test_generate_adaptive_quiz(self, agent, sample_learner_profile):
        """Test adaptive quiz generation"""
        result = await agent.generate_adaptive_quiz(
            topic="Machine Learning",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.APPLY,
            num_questions=5
        )
        
        assert result["status"] == "success"
        assert "quiz" in result
        assert "quality_assessment" in result
        assert "recommendations" in result
        
        # Check quiz structure
        quiz = result["quiz"]
        assert "quiz_id" in quiz
        assert "topic" in quiz
        assert "questions" in quiz
        assert "metadata" in quiz
        
        # Check questions
        questions = quiz["questions"]
        assert len(questions) == 5
        for question in questions:
            assert "question_id" in question
            assert "text" in question
            assert "type" in question
            assert "difficulty" in question
            assert "points" in question
    
    @pytest.mark.asyncio
    async def test_generate_explanation_with_context(self, agent, sample_learner_profile):
        """Test explanation generation with context"""
        result = await agent.generate_explanation_with_context(
            topic="Backpropagation Algorithm",
            learner_profile=sample_learner_profile,
            context={
                "prerequisites": ["calculus", "linear_algebra"],
                "learning_objective": "Understand gradient calculation"
            },
            explanation_type="detailed"
        )
        
        assert result["status"] == "success"
        assert "explanation" in result
        assert "quality_metrics" in result
        
        # Check explanation structure
        explanation = result["explanation"]
        assert "explanation_id" in explanation
        assert "topic" in explanation
        assert "content" in explanation
        assert "pedagogical_features" in explanation
        assert "learner_adaptations" in explanation
        assert "metadata" in explanation
    
    @pytest.mark.asyncio
    async def test_generate_practice_exercise(self, agent, sample_learner_profile):
        """Test practice exercise generation"""
        result = await agent.generate_practice_exercise(
            topic="Linear Regression Implementation",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.APPLY,
            exercise_type="structured"
        )
        
        assert result["status"] == "success"
        assert "exercise" in result
        assert "solution_guide" in result
        assert "adaptation_report" in result
        
        # Check exercise structure
        exercise = result["exercise"]
        assert "exercise_id" in exercise
        assert "topic" in exercise
        assert "type" in exercise
        assert "content" in exercise
        assert "hints" in exercise
        assert "estimated_completion_time" in exercise
    
    @pytest.mark.asyncio
    async def test_generate_intelligent_summary(self, agent, sample_learner_profile):
        """Test intelligent summary generation"""
        content = {
            "title": "Introduction to Deep Learning",
            "sections": [
                {"title": "Neural Networks Basics", "content": "Neural networks are..."},
                {"title": "Training Process", "content": "Training involves..."},
                {"title": "Applications", "content": "Used in computer vision..."}
            ],
            "key_concepts": ["neurons", "layers", "activation", "backpropagation"]
        }
        
        result = await agent.generate_intelligent_summary(
            content=content,
            learner_profile=sample_learner_profile,
            summary_type="key_points"
        )
        
        assert result["status"] == "success"
        assert "summary" in result
        assert "review_questions" in result
        assert "usage_recommendations" in result
        
        # Check summary structure
        summary = result["summary"]
        assert "summary_id" in summary
        assert "type" in summary
        assert "content" in summary
        assert "coverage_score" in summary
        assert "conciseness_score" in summary
    
    # ========== CONTENT ADAPTATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_adapt_content_to_learner(self, agent, sample_learner_profile):
        """Test content adaptation"""
        original_content = {
            "content_id": "content_001",
            "title": "Basic Python Programming",
            "difficulty": "intermediate",
            "content": "Python is a versatile programming language...",
            "format": "text"
        }
        
        result = await agent.adapt_content_to_learner(
            content=original_content,
            learner_profile=sample_learner_profile,
            adaptation_type="full"
        )
        
        assert result["status"] == "success"
        assert "original_content_id" in result
        assert "adapted_content" in result
        assert "adaptations_applied" in result
        assert "adaptation_report" in result
        
        # Check adaptations were applied
        adaptations = result["adaptations_applied"]
        assert len(adaptations) > 0
        assert all(isinstance(adapt, str) for adapt in adaptations)
        
        # Check adaptation report
        report = result["adaptation_report"]
        assert "quality_score" in report
        assert "improvement_areas" in report
        assert "preserved_elements" in report
    
    # ========== CONTENT VALIDATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_validate_content_quality(self, agent):
        """Test content quality validation"""
        content = {
            "content_id": "test_content_001",
            "title": "Test Content",
            "content": "This is educational content about machine learning.",
            "difficulty": "intermediate",
            "format": "text"
        }
        
        result = await agent.validate_content_quality(
            content=content,
            validation_criteria={
                "pedagogical": True,
                "factual": False,  # Skip factual validation for test
                "language": True,
                "accessibility": True
            }
        )
        
        assert result["status"] == "success"
        assert "validation_results" in result
        assert "overall_score" in result
        assert "quality_level" in result
        assert "recommendations" in result
        assert "passing_status" in result
        
        # Check validation results
        validation_results = result["validation_results"]
        assert "pedagogical" in validation_results
        assert "language" in validation_results
        assert "accessibility" in validation_results
        
        # Check overall score is between 0 and 1
        assert 0 <= result["overall_score"] <= 1
    
    # ========== MODULE PLANNING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_plan_learning_module(self, agent):
        """Test learning module planning"""
        target_learners = [
            {
                "skill_level": "intermediate",
                "interests": ["machine_learning", "python"]
            },
            {
                "skill_level": "beginner",
                "interests": ["data_science"]
            }
        ]
        
        result = await agent.plan_learning_module(
            topic="Introduction to Machine Learning",
            target_learners=target_learners,
            duration_hours=8,
            module_type="comprehensive"
        )
        
        assert result["status"] == "success"
        assert "module_plan" in result
        assert "quality_indicators" in result
        
        # Check module plan structure
        plan = result["module_plan"]
        assert "module_id" in plan
        assert "topic" in plan
        assert "duration_hours" in plan
        assert "structure" in plan
        assert "learning_path" in plan
        assert "assessment_plan" in plan
        
        # Check quality indicators
        indicators = result["quality_indicators"]
        assert "coherence_score" in indicators
        assert "progression_quality" in indicators
        assert "audience_match" in indicators
    
    # ========== METRICS ANALYSIS TESTS ==========
    
    @pytest.mark.asyncio
    async def test_analyze_content_metrics(self, agent, sample_learner_profile):
        """Test content metrics analysis"""
        content = {
            "content_id": "metrics_test_001",
            "title": "Machine Learning Metrics",
            "content": "Accuracy, precision, recall, and F1-score are important metrics...",
            "difficulty": "intermediate",
            "format": "interactive",
            "estimated_time": 45
        }
        
        result = await agent.analyze_content_metrics(
            content=content,
            learner_profile=sample_learner_profile
        )
        
        assert result["status"] == "success"
        assert "metrics" in result
        assert "interpretation" in result
        assert "recommendations" in result
        
        # Check metrics structure
        metrics = result["metrics"]
        assert "cognitive_load" in metrics
        assert "engagement" in metrics
        assert "effectiveness" in metrics
        assert "accessibility" in metrics
        assert "personalization_potential" in metrics
        assert "overall_quality" in metrics
        
        # Check interpretation
        interpretation = result["interpretation"]
        assert isinstance(interpretation, dict) or isinstance(interpretation, str)
    
    # ========== BATCH GENERATION TESTS ==========
    
    @pytest.mark.asyncio
    async def test_batch_generate_content(self, agent, sample_content_spec, sample_learner_profile):
        """Test batch content generation"""
        specifications = [
            {"topic": "Topic 1", "content_type": "explanation"},
            {"topic": "Topic 2", "content_type": "exercise"},
            {"topic": "Topic 3", "content_type": "quiz"}
        ]
        
        result = await agent.batch_generate_content(
            specifications=specifications,
            learner_profile=sample_learner_profile,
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
        assert "total" in stats
        assert "successful" in stats
        assert "failed" in stats
        assert "success_rate" in stats
        assert "avg_quality_score" in stats
    
    # ========== ERROR HANDLING TESTS ==========
    
    @pytest.mark.asyncio
    async def test_error_handling_in_generation(self, agent, sample_learner_profile):
        """Test error handling during content generation"""
        # Test with invalid parameters
        result = await agent.generate_adaptive_quiz(
            topic="",  # Empty topic
            learner_profile={},  # Empty profile
            difficulty="invalid_difficulty",  # Invalid difficulty
            num_questions=-5  # Invalid number
        )
        
        # Should handle errors gracefully
        assert result is not None
        assert "status" in result
        # Could be success with defaults or error
    
    @pytest.mark.asyncio
    async def test_agent_status_management(self, agent, sample_message):
        """Test agent status management during operations"""
        # Check initial status
        assert agent.status.value == "idle"
        
        # Create a long-running task
        async def long_task():
            await asyncio.sleep(0.1)
            return {"status": "success"}
        
        # Mock the act method to simulate processing
        with patch.object(agent, '_handle_content_request', new_callable=AsyncMock) as mock_handler:
            mock_handler.return_value = {"status": "success"}
            
            # Run act method
            task = asyncio.create_task(agent.act(sample_message))
            
            # Check status changed to processing
            await asyncio.sleep(0.01)
            assert agent.status.value == "processing"
            
            # Wait for completion
            response = await task
            
            # Check status returned to idle
            assert agent.status.value == "idle"
            assert response.content["status"] == "success"
    
    # ========== PERFORMANCE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_performance_generate_multiple_quizzes(self, agent, sample_learner_profile):
        """Test performance of generating multiple quizzes"""
        import time
        
        start_time = time.time()
        
        # Generate 3 quizzes sequentially
        for i in range(3):
            result = await agent.generate_adaptive_quiz(
                topic=f"Test Topic {i}",
                learner_profile=sample_learner_profile,
                difficulty=DifficultyLevel.APPLY,
                num_questions=3
            )
            assert result["status"] == "success"
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"\nGenerated 3 quizzes in {execution_time:.2f} seconds")
        
        # Should complete in reasonable time (adjust threshold as needed)
        assert execution_time < 5.0  # 5 seconds maximum
    
    @pytest.mark.asyncio
    async def test_memory_usage_tracking(self, agent):
        """Test memory usage tracking"""
        initial_memory_count = len(agent.memory)
        
        # Generate some content to store in memory
        for i in range(5):
            agent.save_to_memory(f"test_item_{i}", {"data": f"value_{i}"})
        
        # Check memory increased
        assert len(agent.memory) == initial_memory_count + 5
        
        # Clear memory with pattern
        agent.clear_memory(pattern="test_item")
        assert len(agent.memory) == initial_memory_count
    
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
            content={"action": "generate_summary", "content": "Test"},
            message_type=MessageType.REQUEST
        )
        
        agent.add_message_to_history(message)
        recent_messages = agent.get_recent_messages(1)
        assert len(recent_messages) == 1
        assert recent_messages[0]["message"] == message
    
    @pytest.mark.asyncio
    async def test_performance_report_generation(self, agent, sample_learner_profile):
        """Test performance report generation"""
        # Generate some content to have metrics
        await agent.generate_adaptive_quiz(
            topic="Test Performance",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.APPLY,
            num_questions=2
        )
        
        # Get performance report
        report = agent.get_performance_report()
        
        assert report is not None
        assert "agent_name" in report
        assert "role" in report
        assert "status" in report
        assert "messages_processed" in report
        assert "content_generation_metrics" in report
        
        # Check content generation metrics
        content_metrics = report["content_generation_metrics"]
        assert "total_content_generated" in content_metrics
        assert "content_by_type" in content_metrics
        assert "avg_generation_time" in content_metrics
        
        # Should have generated at least 1 content item
        assert content_metrics["total_content_generated"] >= 1
    
    # ========== EDGE CASE TESTS ==========
    
    @pytest.mark.asyncio
    async def test_empty_learner_profile(self, agent):
        """Test with empty learner profile"""
        result = await agent.generate_adaptive_quiz(
            topic="Test Topic",
            learner_profile={},  # Empty profile
            difficulty=DifficultyLevel.APPLY,
            num_questions=3
        )
        
        # Should handle gracefully
        assert result["status"] == "success"
        assert "quiz" in result
        
        # Should use defaults when profile is empty
        quiz = result["quiz"]
        assert quiz["metadata"]["adaptive_features"]["style_adaptation"] == "multimodal"
    
    @pytest.mark.asyncio
    async def test_extreme_difficulty_levels(self, agent, sample_learner_profile):
        """Test with extreme difficulty levels"""
        # Test with very easy difficulty
        result_easy = await agent.generate_adaptive_quiz(
            topic="Easy Topic",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.REMEMBER,
            num_questions=3
        )
        assert result_easy["status"] == "success"
        
        # Test with very hard difficulty
        result_hard = await agent.generate_adaptive_quiz(
            topic="Hard Topic",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.CREATE,
            num_questions=3
        )
        assert result_hard["status"] == "success"
        
        # Questions should have different point values
        easy_questions = result_easy["quiz"]["questions"]
        hard_questions = result_hard["quiz"]["questions"]
        
        easy_points = sum(q["points"] for q in easy_questions)
        hard_points = sum(q["points"] for q in hard_questions)
        
        # Hard questions should generally be worth more points
        assert hard_points >= easy_points
    
    @pytest.mark.asyncio
    async def test_large_content_generation(self, agent, sample_learner_profile):
        """Test generation of large content (many questions)"""
        result = await agent.generate_adaptive_quiz(
            topic="Large Quiz",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.APPLY,
            num_questions=20  # Large number of questions
        )
        
        assert result["status"] == "success"
        assert len(result["quiz"]["questions"]) == 20
        
        # Check question distribution
        questions = result["quiz"]["questions"]
        difficulties = [q["difficulty"].value for q in questions]
        
        # Should have progression in difficulties
        unique_difficulties = set(difficulties)
        assert len(unique_difficulties) > 1  # Should have variety
    
    @pytest.mark.asyncio
    async def test_special_characters_in_topic(self, agent, sample_learner_profile):
        """Test with special characters in topic"""
        special_topics = [
            "Machine Learning & AI",
            "Python 3.9+ Features",
            "SQL/NoSQL Databases",
            "C++ vs Python",
            "Éléments d'Intelligence Artificielle"  # Unicode
        ]
        
        for topic in special_topics:
            result = await agent.generate_adaptive_quiz(
                topic=topic,
                learner_profile=sample_learner_profile,
                difficulty=DifficultyLevel.APPLY,
                num_questions=2
            )
            
            assert result["status"] == "success"
            assert result["quiz"]["topic"] == topic
    
    # ========== MOCK TESTING ==========
    
    @pytest.mark.asyncio
    async def test_with_mocked_llm(self, agent, sample_learner_profile):
        """Test with mocked LLM responses"""
        with patch('agents.content_generator_agent.embedding_manager') as mock_embedding:
            # Mock embedding response
            mock_embedding.encode_single.return_value = [0.1, 0.2, 0.3]
            
            result = await agent.generate_explanation_with_context(
                topic="Mocked Topic",
                learner_profile=sample_learner_profile,
                context={},
                explanation_type="detailed"
            )
            
            assert result["status"] == "success"
            mock_embedding.encode_single.assert_called()
    
    # ========== DATA VALIDATION TESTS ==========
    
    def test_content_specification_validation(self):
        """Test ContentSpecification Pydantic model"""
        # Valid specification
        valid_spec = ContentSpecification(
            topic="Valid Topic",
            learning_objectives=["Learn something"],
            target_audience={"skill_level": "beginner"},
            difficulty=DifficultyLevel.UNDERSTAND,
            content_type=ContentType.QUIZ,
            estimated_duration=30
        )
        assert valid_spec.topic == "Valid Topic"
        assert valid_spec.estimated_duration == 30
        
        # Invalid specification (should raise validation error)
        with pytest.raises(Exception):
            ContentSpecification(
                topic="",  # Empty topic
                learning_objectives=[],
                target_audience={},
                difficulty="invalid",  # Invalid difficulty
                content_type="invalid",  # Invalid type
                estimated_duration=0  # Invalid duration
            )
    
    # ========== FINAL COMPREHENSIVE TEST ==========
    
    @pytest.mark.asyncio
    async def test_comprehensive_workflow(self, agent, sample_learner_profile, sample_content_spec):
        """Test complete workflow from content generation to validation"""
        print("\n" + "="*60)
        print("COMPREHENSIVE WORKFLOW TEST")
        print("="*60)
        
        # 1. Generate comprehensive content
        print("1. Generating comprehensive content...")
        content_result = await agent.generate_comprehensive_content(
            specification=sample_content_spec,
            learner_profile=sample_learner_profile,
            context={"course": "AI Fundamentals"}
        )
        assert content_result["status"] == "success"
        
        content_id = content_result["content_id"]
        print(f"   ✓ Content generated: {content_id}")
        
        # 2. Generate adaptive quiz
        print("2. Generating adaptive quiz...")
        quiz_result = await agent.generate_adaptive_quiz(
            topic="Neural Networks Quiz",
            learner_profile=sample_learner_profile,
            difficulty=DifficultyLevel.APPLY,
            num_questions=5
        )
        assert quiz_result["status"] == "success"
        print(f"   ✓ Quiz generated with {len(quiz_result['quiz']['questions'])} questions")
        
        # 3. Generate explanation
        print("3. Generating explanation...")
        explanation_result = await agent.generate_explanation_with_context(
            topic="Backpropagation",
            learner_profile=sample_learner_profile,
            context={"prerequisites": ["calculus"]},
            explanation_type="detailed"
        )
        assert explanation_result["status"] == "success"
        print(f"   ✓ Explanation generated")
        
        # 4. Validate content quality
        print("4. Validating content quality...")
        validation_result = await agent.validate_content_quality(
            content=content_result["module"],
            validation_criteria={"pedagogical": True, "language": True}
        )
        assert validation_result["status"] == "success"
        print(f"   ✓ Content validated with score: {validation_result['overall_score']:.2f}")
        
        # 5. Analyze metrics
        print("5. Analyzing content metrics...")
        metrics_result = await agent.analyze_content_metrics(
            content=content_result["module"],
            learner_profile=sample_learner_profile
        )
        assert metrics_result["status"] == "success"
        print(f"   ✓ Metrics analyzed")
        
        # 6. Get performance report
        print("6. Getting performance report...")
        performance_report = agent.get_performance_report()
        assert performance_report is not None
        print(f"   ✓ Performance report generated")
        print(f"   Total content generated: {performance_report['content_generation_metrics']['total_content_generated']}")
        
        print("\n✅ All workflow steps completed successfully!")
        print("="*60)


# ========== TEST RUNNER ==========
if __name__ == "__main__":
    """Run tests directly"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Content Generator Agent tests")
    parser.add_argument("--test", type=str, help="Specific test to run")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Create test instance
    test_instance = TestContentGeneratorAgent()
    agent = test_instance.agent()
    
    if args.test:
        # Run specific test
        test_method = getattr(test_instance, args.test, None)
        if test_method and callable(test_method):
            print(f"\n🧪 Running test: {args.test}")
            asyncio.run(test_method(agent))
        else:
            print(f"❌ Test '{args.test}' not found")
    else:
        # Run all tests
        print("\n" + "="*60)
        print("RUNNING ALL CONTENT GENERATOR AGENT TESTS")
        print("="*60)
        
        # Run pytest programmatically
        pytest.main([
            __file__,
            "-v" if args.verbose else "",
            "--tb=short"
        ])