"""
Quick Start Guide for the Multi-Agent Recommendation System
"""

# Quick Start Guide

## Installation (2 minutes)

```bash
# 1. Navigate to project
cd c:\Users\ml933\Desktop\Project\multi_agent_recommendation

# 2. Create virtual environment (optional but recommended)
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Running the System

### Option 1: Run Main Script
```bash
python main.py
```
This will:
- Profile a sample learner
- Generate recommendations
- Plan a learning path
- Explain recommendations
- Evaluate the system
- Print results to console

**Expected Output**: JSON with recommendations, explanations, and metrics

### Option 2: Start REST API
```bash
python api_server.py
```

Then open: `http://localhost:8000/docs`

This provides interactive documentation for all endpoints:
- `/recommend` - Get recommendations
- `/generate-content` - Generate quizzes/exercises
- `/explain` - Get explanations
- `/learning-path` - Generate learning pathway
- `/profile-learner` - Analyze learner profile

### Option 3: Run Tests
```bash
pytest tests/test_agents.py -v
```

This validates all agents are working correctly.

---

## Python Integration Example

```python
import asyncio
from orchestrator import Orchestrator
from data.loader import DataLoader

async def main():
    # Initialize
    orchestrator = Orchestrator()
    loader = DataLoader()
    
    # Create sample data
    learner = loader.create_sample_learner("learner_001")
    content = [loader.create_sample_content(f"content_{i}") for i in range(10)]
    
    # Get recommendations
    result = await orchestrator.execute_recommendation_workflow(learner, content)
    
    # Extract recommendations
    recommendations = result['steps']['recommendations']['recommendations']
    
    for rec in recommendations:
        print(f"✓ {rec['title']}: {rec['recommendation_score']:.2%}")
        print(f"  Why: {rec['reasoning']}")

asyncio.run(main())
```

---

## REST API Examples

### Example 1: Get Recommendations
```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d {
    "learner_profile": {
      "learner_id": "user1",
      "completion_rate": 0.8,
      "avg_score": 0.75,
      "total_interactions": 150,
      "time_spent": 3600,
      "interests": ["AI", "ML"]
    },
    "available_content": [
      {
        "id": "content1",
        "title": "ML Basics",
        "type": "tutorial",
        "difficulty": "medium",
        "format": "video",
        "duration": 45,
        "tags": ["ML", "AI"],
        "quality_score": 0.9,
        "prerequisites": []
      }
    ],
    "num_recommendations": 5
  }
```

### Example 2: Generate a Quiz
```bash
curl -X POST "http://localhost:8000/generate-content" \
  -H "Content-Type: application/json" \
  -d {
    "learner_profile": {
      "learner_id": "user1",
      "completion_rate": 0.8,
      "avg_score": 0.75,
      "total_interactions": 150,
      "time_spent": 3600,
      "interests": ["AI", "ML"]
    },
    "topic": "Machine Learning",
    "content_type": "quiz",
    "difficulty": "medium"
  }
```

### Example 3: Get Explanation
```bash
curl -X POST "http://localhost:8000/explain" \
  -H "Content-Type: application/json" \
  -d {
    "recommendation": {
      "content_id": "content1",
      "recommendation_score": 0.85,
      "title": "ML Basics"
    },
    "learner_profile": {
      "learner_id": "user1",
      "completion_rate": 0.8,
      "avg_score": 0.75,
      "total_interactions": 150,
      "time_spent": 3600,
      "interests": ["AI", "ML"]
    }
  }
```

---

## System Architecture at a Glance

```
┌─────────────────────────────────────────────┐
│         Orchestrator (Command Center)        │
└─────────────────────────────────────────────┘
        ↓         ↓         ↓         ↓        ↓
  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌────────┐
  │Profiling│ │  Path   │ │ Content │ │   Rec   │ │  XAI   │
  │ Agent   │ │Planning │ │Generator│ │ Agent   │ │ Agent  │
  │         │ │ Agent   │ │ Agent   │ │         │ │        │
  └─────────┘ └─────────┘ └─────────┘ └─────────┘ └────────┘
        ↓         ↓         ↓         ↓        ↓
  ┌─────────────────────────────────────────────┐
  │    Data Pipeline | Embeddings | Database    │
  └─────────────────────────────────────────────┘
```

---

## Key Concepts

### Learning Styles (Adaptive Content)
- **Visual**: Diagrams, infographics, videos
- **Auditory**: Audio lectures, discussions
- **Kinesthetic**: Hands-on, simulations
- **Reading-Writing**: Text, detailed explanations

### Skill Levels
- **Beginner**: Foundational concepts
- **Intermediate**: Practical applications
- **Advanced**: Specialized topics
- **Expert**: Research-level content

### Recommendation Methods
- **Content-Based**: Matches learner interests & style
- **Collaborative**: Learns from similar learners
- **Hybrid**: Combines both approaches

### Explainability
- **Feature Importance**: Why was this recommended?
- **Counterfactual**: What if your profile changed?
- **Reasoning Chain**: Step-by-step explanation
- **Trust Score**: How trustworthy is this recommendation?

---

## Configuration

Edit `config.py` to customize:

```python
# LLM Configuration
LLM_PROVIDER = "openai"  # or "anthropic", "local"
LLM_MODEL = "gpt-4-turbo-preview"
OPENAI_API_KEY = "your-key-here"

# Database
DATABASE_URL = "sqlite:///./recommendation_system.db"

# Evaluation
EVAL_NDCG_K = 10
EVAL_MRR_K = 10
EVAL_RECALL_K = [5, 10, 20]
```

---

## Common Tasks

### Task 1: Evaluate System Performance
```python
from evaluation.metrics import EvaluationMetrics

evaluator = EvaluationMetrics()

# Calculate NDCG
ndcg = evaluator.ndcg_k(relevance_scores, k=10)
print(f"NDCG@10: {ndcg:.3f}")

# Calculate diversity
diversity = evaluator.diversity(recommendations)
print(f"Diversity: {diversity:.3f}")
```

### Task 2: Profile Multiple Learners
```python
from data.loader import DataLoader
from orchestrator import Orchestrator
import asyncio

async def profile_many():
    orchestrator = Orchestrator()
    loader = DataLoader()
    
    learners = [loader.create_sample_learner(f"user_{i}") for i in range(100)]
    tasks = [
        orchestrator.profiling_agent.profile_learner(learner)
        for learner in learners
    ]
    
    results = await asyncio.gather(*tasks)
    return results

asyncio.run(profile_many())
```

### Task 3: Generate Learning Path
```python
from orchestrator import Orchestrator

async def generate_path():
    orchestrator = Orchestrator()
    
    result = await orchestrator.path_planning_agent.act({
        'action': 'plan_pathway',
        'learner_profile': {...},
        'available_content': [...]
    })
    
    return result['pathway']
```

---

## Troubleshooting

### Error: ModuleNotFoundError
```bash
# Solution: Set PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%cd%  # Windows
```

### Error: No module named 'langchain'
```bash
# Solution: Install dependencies
pip install -r requirements.txt --upgrade
```

### Error: Database connection failed
```bash
# Solution: Initialize database
python -c "from utils.db import init_db; init_db()"
```

### Error: Async errors in sync context
```python
# Solution: Use asyncio.run()
import asyncio
result = asyncio.run(orchestrator.some_async_method())
```

---

## Files Reference

| File | Purpose |
|------|---------|
| `main.py` | Entry point - Run full demo |
| `api_server.py` | REST API server |
| `orchestrator.py` | System coordinator |
| `agents/profiling_agent.py` | Learner analysis |
| `agents/path_planning_agent.py` | Path planning |
| `agents/content_generator_agent.py` | Content creation |
| `agents/recommendation_agent.py` | Recommendations |
| `xai/xai_agent.py` | Explanations |
| `evaluation/metrics.py` | Evaluation metrics |
| `data/loader.py` | Data handling |
| `utils/db.py` | Database models |
| `config.py` | Configuration |
| `tests/test_agents.py` | Unit tests |

---

## Next Steps

1. ✅ **Installation**: Run `pip install -r requirements.txt`
2. ✅ **Validation**: Run `pytest tests/`
3. ✅ **Demo**: Run `python main.py`
4. ✅ **API**: Run `python api_server.py` and visit `/docs`
5. 📋 **Integration**: Follow INTEGRATION_GUIDE.md for your platform
6. 🔧 **Configuration**: Edit `config.py` for your settings
7. 🚀 **Deployment**: Deploy using Docker or your preferred method

---

## Support Resources

- **README.md**: Complete documentation
- **INTEGRATION_GUIDE.md**: Integration instructions
- **PROJECT_SUMMARY.md**: Project overview
- **API Docs**: http://localhost:8000/docs (when running)
- **Tests**: `tests/test_agents.py` for examples
- **Code Comments**: Detailed docstrings in all files

---

## Performance Tips

- Use `asyncio` for concurrent requests
- Cache embeddings for repeated content
- Batch process multiple learners
- Use Redis for caching
- Deploy with load balancing

---

**Ready to get started? Run: `python main.py`**
