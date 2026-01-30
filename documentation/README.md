"""
README - Multi-Agent Generative Recommendation System for Personalized Learning
"""

# Explainable Multi-Agent Generative Recommendation System for Personalized Learning

## Overview

This system combines **Agentic AI**, **Generative AI**, and **Explainable AI (XAI)** to create personalized, adaptive learning recommendations and content generation for e-learning platforms.

### Key Features

- **Multi-Agent Architecture**: 5 specialized agents working collaboratively
- **Personalized Recommendations**: Hybrid filtering approach (collaborative + content-based)
- **Dynamic Content Generation**: LLM-powered quiz, exercise, and explanation generation
- **Explainable Decisions**: SHAP, LIME, and counterfactual explanations
- **Learning Path Planning**: Graph-based prerequisite resolution
- **Trust & Transparency**: User trust assessment and feedback integration

## Architecture

### Agents

1. **Profiling Agent** - Analyzes learner profiles and learning styles
   - Learning style detection (visual, auditory, kinesthetic, reading-writing)
   - Skill level assessment
   - Interest extraction
   - Learner clustering

2. **Path Planning Agent** - Plans personalized learning pathways
   - Prerequisite graph construction
   - Topological sorting for content sequencing
   - Difficulty progression analysis
   - Adaptive pacing

3. **Content Generator** - Generates personalized learning content
   - Quiz generation with learning-style adaptation
   - Explanations tailored to learner profile
   - Exercise generation
   - Content summarization

4. **Recommendation Agent** - Recommends learning content
   - Content-based filtering
   - Collaborative filtering
   - Hybrid scoring
   - Diversity and novelty boosting

5. **XAI Agent** - Provides explainability
   - Feature importance calculations (SHAP-like)
   - Counterfactual explanations
   - Reasoning chains
   - Trust assessment

### Orchestrator

Coordinates all agents, manages workflows, and handles agent communication.

## Project Structure

```
multi_agent_recommendation/
├── agents/
│   ├── base_agent.py          # Base agent class
│   ├── profiling_agent.py     # Profiling agent
│   ├── path_planning_agent.py # Path planning agent
│   ├── content_generator_agent.py
│   ├── recommendation_agent.py
│   └── __init__.py
├── xai/
│   ├── xai_agent.py           # Explainability agent
│   └── __init__.py
├── evaluation/
│   ├── metrics.py             # Evaluation metrics
│   └── __init__.py
├── data/
│   ├── loader.py              # Data loading utilities
│   └── __init__.py
├── utils/
│   ├── logger.py              # Logging utilities
│   ├── embeddings.py          # Embedding management
│   ├── db.py                  # Database models
│   └── __init__.py
├── tests/
│   ├── test_agents.py         # Unit tests
│   └── __init__.py
├── config.py                  # Configuration
├── orchestrator.py            # System orchestrator
├── main.py                    # Entry point
├── requirements.txt           # Dependencies
├── .env.example               # Environment template
└── README.md
```

## Installation

### Prerequisites

- Python 3.9+
- pip or conda

### Setup

1. **Clone/Navigate to project**
   ```bash
   cd multi_agent_recommendation
   ```

2. **Create virtual environment (optional but recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys and settings
   ```

5. **Initialize database**
   ```bash
   python -c "from utils.db import init_db; init_db()"
   ```

## Usage

### Quick Start

```python
import asyncio
from orchestrator import Orchestrator
from data.loader import DataLoader

async def main():
    orchestrator = Orchestrator()
    loader = DataLoader()
    
    # Create sample learner
    learner = loader.create_sample_learner("learner_001")
    
    # Create sample content
    content = [loader.create_sample_content(f"content_{i}") for i in range(10)]
    
    # Execute recommendation workflow
    result = await orchestrator.execute_recommendation_workflow(learner, content)
    print(result)

asyncio.run(main())
```

### Run Full System

```bash
python main.py
```

### Run Tests

```bash
pytest tests/ -v
```

## API/Workflow Examples

### 1. Generate Recommendations

```python
workflow = await orchestrator.execute_recommendation_workflow(
    learner_data={
        'learner_id': 'user_123',
        'completion_rate': 0.85,
        'avg_score': 0.75,
        'interests': ['AI', 'ML'],
        'preferences': {...}
    },
    available_content=[...]
)
```

### 2. Generate Content

```python
content = await orchestrator.execute_content_generation_workflow(
    learner_profile=learner,
    topic='Machine Learning',
    content_type='quiz'  # or 'explanation', 'exercise'
)
```

### 3. Get Explanations

```python
explanation = await xai_agent.act(
    AgentMessage(
        sender="User",
        receiver="XAI",
        content={
            'action': 'explain_recommendation',
            'recommendation': rec,
            'learner_profile': learner
        }
    )
)
```

## Evaluation Metrics

### Recommendation Metrics

- **NDCG@K**: Normalized Discounted Cumulative Gain
- **MRR@K**: Mean Reciprocal Rank
- **Recall@K**: Fraction of relevant items in top-K
- **Precision@K**: Fraction of top-K that are relevant
- **Coverage**: Catalog coverage
- **Diversity**: Diversity of recommendations

### Content Generation Metrics

- **ROUGE**: Reference-based evaluation
- **Readability**: Flesch reading ease
- **Coherence**: Text coherence assessment

### Explainability Metrics

- **Faithfulness**: Does explanation match model behavior?
- **Plausibility**: Does explanation make intuitive sense?
- **Trust Score**: Overall user trust assessment

## Data Sources

Supports loading from:

- **OULAD** (Open University Learning Analytics Dataset)
- **EdNet** (Educational Data Mining)
- **Moodle Logs** (Learning Management System)

## Configuration

Edit `config.py` to customize:

- LLM provider and model
- Embedding model
- Agent names
- Database URL
- RAG parameters
- Evaluation thresholds

## Integration with LLMs

The system is designed for integration with various LLM providers:

- **OpenAI**: GPT-4, GPT-3.5
- **Anthropic**: Claude
- **Open Source**: Llama, Mistral (via LangChain)

Update `config.py` and implement LLM calls in agents using LangChain.

## Future Enhancements

- [ ] Real LLM integration with LangChain
- [ ] Advanced RAG system with vector database
- [ ] Graph neural networks for content graphs
- [ ] Reinforcement learning for path planning
- [ ] Advanced SHAP/LIME implementations
- [ ] User interface (web dashboard)
- [ ] Real-time recommendation serving
- [ ] A/B testing framework
- [ ] Learner outcome prediction

## Performance Optimization

- Implement caching for embeddings
- Use batch processing for content scoring
- Implement async I/O for database operations
- Add model quantization for faster inference
- Use approximate nearest neighbors for similarity search

## Troubleshooting

### Missing dependencies
```bash
pip install -r requirements.txt --upgrade
```

### Database errors
```bash
python -c "from utils.db import init_db; init_db()"
```

### Import errors
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## License

[Add your license here]

## References

- OULAD Dataset: https://research.ou.nl/en/datasets/oulad
- SHAP: https://github.com/slundberg/shap
- LangChain: https://github.com/langchain-ai/langchain
- LIME: https://github.com/marcotcr/lime

## Contributing

[Add contribution guidelines]

## Contact

[Add contact information]
