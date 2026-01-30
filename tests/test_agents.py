"""
Unit tests for the recommendation system
"""
import pytest
import asyncio
from agents.profiling_agent import ProfilingAgent
from agents.path_planning_agent import PathPlanningAgent
from agents.content_generator_agent import ContentGeneratorAgent
from agents.recommendation_agent import RecommendationAgent
from multi_agent_recommendation.agents.xai_agent import XAIAgent
from agents.base_agent import AgentMessage
from data.loader import DataLoader


@pytest.fixture
def profiling_agent():
    return ProfilingAgent()


@pytest.fixture
def recommendation_agent():
    return RecommendationAgent()


@pytest.fixture
def xai_agent():
    return XAIAgent()


@pytest.fixture
def sample_learner():
    return DataLoader().create_sample_learner("test_learner_001")


@pytest.fixture
def sample_content():
    loader = DataLoader()
    return [loader.create_sample_content(f"test_content_{i}") for i in range(5)]


@pytest.mark.asyncio
async def test_profiling_agent(profiling_agent, sample_learner):
    """Test profiling agent"""
    message = AgentMessage(
        sender="Test",
        receiver="ProfileAgent",
        content={
            'action': 'profile_learner',
            'learner_data': sample_learner
        },
        message_type="request"
    )
    
    response = await profiling_agent.act(message)
    
    assert response.content.get('status') == 'success'
    assert 'profile' in response.content
    
    profile = response.content['profile']
    assert 'learning_style' in profile
    assert 'skill_level' in profile
    assert 'profile_embedding' in profile


@pytest.mark.asyncio
async def test_recommendation_agent(recommendation_agent, sample_learner, sample_content):
    """Test recommendation agent"""
    message = AgentMessage(
        sender="Test",
        receiver="RecommendationAgent",
        content={
            'action': 'recommend',
            'learner_profile': sample_learner,
            'learner_id': sample_learner.get('learner_id'),
            'available_content': sample_content,
            'num_recommendations': 3
        },
        message_type="request"
    )
    
    response = await recommendation_agent.act(message)
    
    assert response.content.get('status') == 'success'
    assert 'recommendations' in response.content
    assert len(response.content['recommendations']) <= 3


@pytest.mark.asyncio
async def test_xai_agent(xai_agent, sample_learner):
    """Test XAI agent"""
    recommendation = {
        'content_id': 'test_content_1',
        'recommendation_score': 0.8,
        'title': 'Test Content'
    }
    
    message = AgentMessage(
        sender="Test",
        receiver="XAIAgent",
        content={
            'action': 'explain_recommendation',
            'recommendation': recommendation,
            'learner_profile': sample_learner
        },
        message_type="request"
    )
    
    response = await xai_agent.act(message)
    
    assert response.content.get('status') == 'success'
    assert 'explanation' in response.content
    
    explanation = response.content['explanation']
    assert 'feature_importance' in explanation
    assert 'natural_language_explanation' in explanation


@pytest.mark.asyncio
async def test_path_planning_agent(sample_learner, sample_content):
    """Test path planning agent"""
    agent = PathPlanningAgent()
    
    message = AgentMessage(
        sender="Test",
        receiver="PathPlanningAgent",
        content={
            'action': 'plan_pathway',
            'learner_profile': sample_learner,
            'available_content': sample_content
        },
        message_type="request"
    )
    
    response = await agent.act(message)
    
    assert response.content.get('status') == 'success'
    assert 'pathway' in response.content


@pytest.mark.asyncio
async def test_content_generator(sample_learner):
    """Test content generator agent"""
    agent = ContentGeneratorAgent()
    
    message = AgentMessage(
        sender="Test",
        receiver="ContentGenerator",
        content={
            'action': 'generate_quiz',
            'topic': 'Machine Learning',
            'learner_profile': sample_learner,
            'num_questions': 3
        },
        message_type="request"
    )
    
    response = await agent.act(message)
    
    assert response.content.get('status') == 'success'
    assert 'quiz' in response.content
    
    quiz = response.content['quiz']
    assert len(quiz.get('questions', [])) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
