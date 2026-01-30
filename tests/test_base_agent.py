# tests/test_base_agent.py
import pytest
import asyncio
from agents.base_agent import BaseAgent, AgentMessage, MessageType
from agents.profiling_agent import ProfilingAgent

def test_base_agent_initialization():
    """Test agent initialization"""
    agent = ProfilingAgent()
    
    assert agent.name == "profiling_agent"
    assert agent.role == "Analyze learner profiles and learning styles"
    assert "profile_analysis" in agent.capabilities
    assert agent.status.value == "idle"

@pytest.mark.asyncio
async def test_agent_message_processing():
    """Test message processing"""
    agent = ProfilingAgent()
    
    # Créer un message de test
    test_message = AgentMessage(
        sender="orchestrator",
        receiver="profiling_agent",
        content={"student_id": "student_123", "data": "test_data"},
        message_type=MessageType.REQUEST
    )
    
    # Traiter le message
    response = await agent.process_message(test_message)
    
    assert response is not None
    assert response.sender == "profiling_agent"
    assert response.receiver == "orchestrator"
    assert "learning_style" in response.content

def test_agent_memory():
    """Test agent memory operations"""
    agent = ProfilingAgent()
    
    # Sauvegarder en mémoire
    agent.save_to_memory("test_key", "test_value")
    
    # Récupérer de la mémoire
    value = agent.get_from_memory("test_key")
    assert value == "test_value"
    
    # Performance report
    report = agent.get_performance_report()
    assert report["agent_name"] == "profiling_agent"