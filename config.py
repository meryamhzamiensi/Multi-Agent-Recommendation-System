"""
Configuration module for the Multi-Agent Recommendation System
"""

from typing import Optional
from pydantic_settings import BaseSettings  # ✅ use pydantic-settings now


class Settings(BaseSettings):
    """Application settings"""

    # LLM Configuration
    LLM_PROVIDER: str = "openai"  # openai, anthropic, or local
    LLM_MODEL: str = "gpt-4-turbo-preview"
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 2048
    OPENAI_API_KEY: Optional[str] = None

    # Embedding Configuration
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384

    # Agent Configuration
    PROFILING_AGENT_NAME: str = "ProfileAgent"
    PATH_PLANNING_AGENT_NAME: str = "PathPlanningAgent"
    CONTENT_GENERATOR_NAME: str = "ContentGenerator"
    RECOMMENDATION_AGENT_NAME: str = "RecommendationAgent"
    XAI_AGENT_NAME: str = "XAIAgent"

    # RAG Configuration
    RAG_CHUNK_SIZE: int = 1024
    RAG_CHUNK_OVERLAP: int = 100
    RAG_TOP_K: int = 5

    # Database Configuration
    DATABASE_URL: str = "sqlite:///./recommendation_system.db"

    # XAI Configuration
    XAI_METHOD: str = "hybrid"  # hybrid, shap, lime, counterfactual
    SHAP_BACKGROUND_SIZE: int = 100

    # Evaluation Configuration
    EVAL_NDCG_K: int = 10
    EVAL_MRR_K: int = 10
    EVAL_RECALL_K: list[int] = [5, 10, 20]

    # Data Configuration
    DATA_DIR: str = "./data"
    CACHE_DIR: str = "./cache"
    OUTPUT_DIR: str = "./outputs"

    class Config:
        env_file = ".env"
        case_sensitive = True


# Load settings
settings = Settings()
