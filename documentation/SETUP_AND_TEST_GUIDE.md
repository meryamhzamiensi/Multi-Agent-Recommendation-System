# Project Setup and Testing Guide

## 📋 Project Organization

```
multi_agent_recommendation/
├── agents/                          # Multi-agent implementations
│   ├── __init__.py
│   ├── profiling_agent.py           # Learner profile analysis
│   ├── path_planning_agent.py       # Learning path optimization
│   ├── content_generator_agent.py   # Content generation
│   ├── recommendation_agent.py      # Recommendation ranking
│   ├── xai_agent.py                 # Explanation generation
│   └── base_agent.py                # Base agent class
├── data/                            # Data handling
│   ├── __init__.py
│   ├── loaders.py                   # Dataset loaders (OULAD, EdNet, Moodle)
│   ├── preprocessors.py             # Data preprocessing
│   └── datasets.py                  # Dataset classes
├── xai/                             # Explainability module
│   ├── __init__.py
│   ├── shap_explainer.py            # SHAP implementation
│   ├── lime_explainer.py            # LIME implementation
│   ├── counterfactual.py            # Counterfactual explanations
│   └── explanation_formatter.py     # Format explanations
├── evaluation/                      # Evaluation metrics
│   ├── __init__.py
│   ├── recommendation_metrics.py    # NDCG, MRR, Recall@K
│   ├── generation_metrics.py        # BERTScore, ROUGE
│   ├── xai_metrics.py               # Faithfulness, plausibility
│   └── user_study.py                # Trust evaluation
├── utils/                           # Utility functions
│   ├── __init__.py
│   ├── embeddings.py                # Embedding utilities
│   ├── graph_utils.py               # Graph operations
│   ├── rag_utils.py                 # RAG utilities
│   ├── logging_utils.py             # Logging setup
│   └── validators.py                # Data validation
├── tests/                           # Test suite
│   ├── __init__.py
│   ├── test_agents/                 # Agent tests
│   ├── test_xai/                    # XAI tests
│   ├── test_evaluation/             # Evaluation tests
│   ├── test_data/                   # Data handling tests
│   ├── test_integration.py          # Integration tests
│   └── fixtures/                    # Test data fixtures
├── config/                          # Configuration files
│   ├── __init__.py
│   ├── settings.py                  # Main settings
│   ├── agent_config.yaml            # Agent configurations
│   └── model_config.yaml            # Model configurations
├── api/                             # API endpoints
│   ├── __init__.py
│   ├── routes.py                    # API routes
│   ├── schemas.py                   # Request/response schemas
│   └── middleware.py                # API middleware
├── scripts/                         # Utility scripts
│   ├── setup_db.py                  # Database initialization
│   ├── load_data.py                 # Data loading scripts
│   └── run_evaluation.py            # Run evaluations
├── config.py                        # Configuration loader
├── main.py                          # Main entry point
├── orchestrator.py                  # Agent orchestrator
├── api_server.py                    # FastAPI server
├── requirements.txt                 # Python dependencies
├── setup.py                         # Package setup
├── pytest.ini                       # Pytest configuration
├── .env.example                     # Environment variables template
├── .gitignore                       # Git ignore
├── Dockerfile                       # Docker configuration
├── docker-compose.yml               # Docker compose
├── README.md                        # Project README
└── PROJECT_SUMMARY.md               # Project overview
```

---

## 🚀 Step-by-Step Setup

### 1. **Prerequisites**
- Python 3.10+
- pip (Python package manager)
- Git
- (Optional) Docker for containerization

### 2. **Install Python Dependencies**

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Additional development dependencies
pip install pytest-cov pytest-xdist ipython jupyter
```

### 3. **Environment Configuration**

```bash
# Copy environment template
cp .env.example .env

# Edit .env file with your settings
# Required variables:
# OPENAI_API_KEY=your_key_here
# LLM_MODEL=gpt-4
# EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
# DATABASE_URL=sqlite:///./data/recommendations.db
# RAG_VECTOR_DB=faiss
# BATCH_SIZE=32
# LOG_LEVEL=INFO
```

### 4. **Database Setup**

```bash
# Initialize database
python scripts/setup_db.py

# Load sample data
python scripts/load_data.py --dataset oulad --limit 1000
```

---

## ✅ Testing Strategy

### Test Levels

1. **Unit Tests** - Test individual components
2. **Integration Tests** - Test component interactions
3. **System Tests** - Test full pipeline
4. **Performance Tests** - Benchmark components
5. **Evaluation Tests** - Test metrics and evaluation

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_agents/test_profiling_agent.py

# Run with coverage report
pytest --cov=. --cov-report=html

# Run in parallel (faster)
pytest -n auto

# Run with verbose output
pytest -v

# Run only failing tests
pytest --lf

# Run specific test by name
pytest -k "test_agent_communication"
```

### Test Structure

```
tests/
├── conftest.py                      # Pytest configuration & fixtures
├── test_agents/
│   ├── test_profiling_agent.py      # Profiling agent tests
│   ├── test_path_planning_agent.py  # Path planning tests
│   ├── test_content_generator.py    # Content generation tests
│   ├── test_recommendation_agent.py # Recommendation tests
│   ├── test_xai_agent.py            # XAI agent tests
│   └── test_base_agent.py           # Base agent tests
├── test_xai/
│   ├── test_shap_explainer.py       # SHAP tests
│   ├── test_lime_explainer.py       # LIME tests
│   ├── test_counterfactual.py       # Counterfactual tests
│   └── test_explanation_format.py   # Formatting tests
├── test_evaluation/
│   ├── test_rec_metrics.py          # Recommendation metrics
│   ├── test_gen_metrics.py          # Generation metrics
│   ├── test_xai_metrics.py          # XAI metrics
│   └── test_user_study.py           # User study tests
├── test_data/
│   ├── test_loaders.py              # Data loading tests
│   ├── test_preprocessors.py        # Preprocessing tests
│   └── test_datasets.py             # Dataset tests
├── test_utils/
│   ├── test_embeddings.py           # Embedding tests
│   ├── test_graph_utils.py          # Graph utility tests
│   └── test_rag.py                  # RAG tests
├── test_api/
│   └── test_endpoints.py            # API endpoint tests
├── test_integration.py              # Full pipeline integration tests
└── fixtures/
    ├── sample_learner.json          # Sample learner profile
    ├── sample_courses.json          # Sample course data
    ├── sample_interactions.json     # Sample interaction logs
    └── mock_llm_responses.json      # Mock LLM responses
```

---

## 📊 Running the Project

### 1. **Development Mode**

```bash
# Run main pipeline
python main.py --mode development --debug

# Run with specific configuration
python main.py --config config/settings.py --agents profiling,planning
```

### 2. **API Server**

```bash
# Start FastAPI server
python api_server.py

# Access API documentation
# http://localhost:8000/docs

# Health check
curl http://localhost:8000/health
```

### 3. **Interactive Notebook**

```bash
# Start Jupyter
jupyter notebook

# Create new notebook for experimentation
# Use notebooks/ directory for exploration
```

### 4. **Docker Deployment**

```bash
# Build image
docker build -t multi-agent-recommendation .

# Run container
docker run -p 8000:8000 --env-file .env multi-agent-recommendation

# Using docker-compose
docker-compose up -d
```

---

## 🧪 Test Examples

### Example 1: Unit Test - Profiling Agent

```python
# tests/test_agents/test_profiling_agent.py
import pytest
from agents.profiling_agent import ProfilingAgent

@pytest.fixture
def profiling_agent():
    return ProfilingAgent(model="gpt-4")

def test_profile_analysis(profiling_agent):
    learner_interactions = {
        "course_id": "CS101",
        "interactions": [{"type": "view", "duration": 300}]
    }
    profile = profiling_agent.analyze_profile(learner_interactions)
    assert profile["style"] in ["visual", "kinesthetic", "reading"]
    assert 0 <= profile["knowledge_level"] <= 1

def test_style_classification(profiling_agent):
    # Test VARK learning style classification
    interactions = [...]
    style = profiling_agent.classify_learning_style(interactions)
    assert isinstance(style, dict)
```

### Example 2: Integration Test

```python
# tests/test_integration.py
@pytest.mark.asyncio
async def test_full_pipeline():
    # Test complete recommendation flow
    system = RecommendationSystem()
    learner_id = "student_001"
    
    # Profile analysis
    profile = await system.profile_agent.analyze(learner_id)
    assert profile is not None
    
    # Path planning
    path = await system.planning_agent.plan(profile)
    assert len(path) > 0
    
    # Content generation
    content = await system.generator.generate(path)
    assert content["resources"] is not None
    
    # Recommendation
    recommendations = await system.recommendation_agent.rank(content)
    assert len(recommendations) > 0
    
    # Explanation
    explanation = await system.xai_agent.explain(recommendations)
    assert explanation["reasoning"] is not None
```

### Example 3: Evaluation Test

```python
# tests/test_evaluation/test_metrics.py
def test_ndcg_calculation():
    from evaluation.recommendation_metrics import compute_ndcg
    
    y_true = [1, 0, 0, 1, 0]  # Relevant items
    y_pred = [0.9, 0.8, 0.7, 0.6, 0.5]  # Predicted scores
    
    ndcg = compute_ndcg(y_true, y_pred)
    assert 0 <= ndcg <= 1

def test_bert_score_generation():
    from evaluation.generation_metrics import compute_bert_score
    
    reference = "Python is a programming language"
    candidate = "Python is a coding language"
    
    score = compute_bert_score(reference, candidate)
    assert 0 <= score <= 1
```

---

## 📈 Performance Testing

```bash
# Run performance benchmarks
pytest tests/ -v --durations=10

# Memory profiling
pip install memory-profiler
python -m memory_profiler main.py

# CPU profiling
pip install line-profiler
python -m cProfile -s cumulative main.py
```

---

## 📝 Logging and Monitoring

```python
# Configure logging (in config.py)
import logging
from utils.logging_utils import setup_logging

logger = setup_logging(
    name="multi_agent_system",
    level="INFO",
    log_file="logs/system.log"
)

# Usage
logger.info(f"Profiling learner {learner_id}")
logger.error(f"Generation failed: {error}")
```

---

## 🔍 Validation Checklist

Before running tests:

- [ ] Python 3.10+ installed
- [ ] Virtual environment created and activated
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] `.env` file configured with API keys
- [ ] Database initialized (`python scripts/setup_db.py`)
- [ ] Sample data loaded (`python scripts/load_data.py`)
- [ ] All directories have `__init__.py` files
- [ ] No syntax errors (`python -m py_compile **/*.py`)

---

## 🚨 Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Ensure virtual environment is activated
   which python  # Should show venv path
   pip list     # Check installed packages
   ```

2. **Missing Dependencies**
   ```bash
   pip install -r requirements.txt --upgrade
   ```

3. **API Key Issues**
   ```bash
   # Check .env file
   cat .env | grep OPENAI_API_KEY
   ```

4. **Database Issues**
   ```bash
   # Reset database
   rm data/recommendations.db
   python scripts/setup_db.py
   ```

5. **Test Failures**
   ```bash
   # Run with verbose output
   pytest -v -s
   
   # Show local variables on failure
   pytest -l
   ```

---

## 📚 Next Steps

1. ✅ Set up environment and dependencies
2. ✅ Run unit tests for each agent
3. ✅ Run integration tests
4. ✅ Run full evaluation suite
5. ✅ Deploy API server
6. ✅ Run user study evaluation
7. ✅ Generate performance reports

---

## 📞 Support

For issues or questions:
- Check logs in `logs/` directory
- Review test failures: `pytest -v`
- Check API documentation: `http://localhost:8000/docs`
