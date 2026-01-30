"""Pytest configuration and shared fixtures"""
import os
import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")


@pytest.fixture(scope="session")
def test_config():
    """Provide test configuration"""
    return {
        "debug": True,
        "llm_model": "gpt-3.5-turbo",  # Use cheaper model for testing
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "vector_db": "faiss",
        "batch_size": 32,
    }


@pytest.fixture
def sample_learner():
    """Sample learner profile"""
    return {
        "learner_id": "test_learner_001",
        "name": "John Doe",
        "learning_style": "visual",
        "knowledge_level": 0.5,
        "interactions": [
            {"type": "view", "content_id": "vid_001", "duration": 300},
            {"type": "quiz", "content_id": "quiz_001", "score": 0.8},
            {"type": "forum", "content_id": "post_001", "engagement": 0.6},
        ],
        "courses": ["CS101", "MATH201"],
    }


@pytest.fixture
def sample_courses():
    """Sample course data"""
    return [
        {
            "course_id": "CS101",
            "title": "Introduction to Python",
            "description": "Learn Python basics",
            "level": "beginner",
            "resources": [
                {"type": "video", "id": "vid_001", "duration": 600},
                {"type": "quiz", "id": "quiz_001", "difficulty": 0.5},
            ],
        },
        {
            "course_id": "MATH201",
            "title": "Linear Algebra",
            "description": "Advanced linear algebra",
            "level": "intermediate",
            "resources": [
                {"type": "lecture", "id": "lec_001", "duration": 900},
                {"type": "exercise", "id": "ex_001", "difficulty": 0.7},
            ],
        },
    ]


@pytest.fixture
def sample_interactions():
    """Sample interaction logs"""
    return [
        {
            "learner_id": "test_learner_001",
            "content_id": "vid_001",
            "interaction_type": "view",
            "timestamp": "2024-01-20T10:00:00Z",
            "duration": 300,
        },
        {
            "learner_id": "test_learner_001",
            "content_id": "quiz_001",
            "interaction_type": "quiz_attempt",
            "timestamp": "2024-01-20T11:00:00Z",
            "score": 0.8,
        },
        {
            "learner_id": "test_learner_001",
            "content_id": "post_001",
            "interaction_type": "forum_post",
            "timestamp": "2024-01-20T12:00:00Z",
            "engagement": 0.6,
        },
    ]


@pytest.fixture
def mock_llm_responses():
    """Mock LLM responses for testing"""
    return {
        "profile_summary": "Student shows strong visual learning preference with solid foundational knowledge in programming.",
        "learning_path": [
            "CS101 -> MATH201 -> CS202",
            "Estimated duration: 4 weeks",
        ],
        "content_suggestion": "Recommended video on Python decorators with hands-on exercises",
        "explanation": "We recommend this course because: 1) Your learning style is visual (85% match), 2) Your knowledge level is intermediate (60% confidence), 3) You completed CS101 successfully.",
    }


@pytest.fixture
def test_db(tmp_path):
    """Temporary test database"""
    db_path = tmp_path / "test.db"
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
    yield str(db_path)


@pytest.fixture
def test_embeddings():
    """Sample embeddings for testing"""
    import numpy as np

    return {
        "learner_001": np.random.rand(384),
        "content_001": np.random.rand(384),
        "course_001": np.random.rand(384),
    }


# Markers for test categorization
def pytest_configure(config):
    config.addinivalue_line("markers", "unit: mark test as a unit test")
    config.addinivalue_line("markers", "integration: mark test as an integration test")
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "async: mark test as async")
