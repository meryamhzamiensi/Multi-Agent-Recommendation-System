"""
Main entry point for the Multi-Agent Recommendation System
"""
import asyncio
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from orchestrator import Orchestrator
from evaluation.metrics import EvaluationMetrics
from data.loader import DataLoader
from utils.db import init_db
from utils.logger import setup_logger
import json


async def main():
    """Main application entry point"""
    
    logger = setup_logger("Main")
    logger.info("Starting Multi-Agent Recommendation System")
    
    # Initialize database
    init_db()
    logger.info("Database initialized")
    
    # Initialize components
    orchestrator = Orchestrator()
    evaluator = EvaluationMetrics()
    data_loader = DataLoader()
    
    # Create sample data
    logger.info("Creating sample data")
    sample_learner = data_loader.create_sample_learner("learner_001")
    sample_content = [
        data_loader.create_sample_content(f"content_{i:03d}")
        for i in range(1, 11)
    ]
    
    # Execute recommendation workflow
    logger.info("Executing recommendation workflow")
    workflow_result = await orchestrator.execute_recommendation_workflow(
        sample_learner,
        sample_content
    )
    
    # Print results
    logger.info("=== WORKFLOW RESULTS ===")
    print(json.dumps(workflow_result, indent=2, default=str))
    
    # Evaluate recommendations
    logger.info("Evaluating recommendations")
    recommendations = workflow_result['steps']['recommendations'].get('recommendations', [])
    
    if recommendations:
        # Calculate metrics
        relevances = [r.get('recommendation_score', 0.5) for r in recommendations]
        ndcg = evaluator.ndcg_k(relevances, k=5)
        
        print("\n=== EVALUATION METRICS ===")
        print(f"NDCG@5: {ndcg:.3f}")
        print(f"Number of recommendations: {len(recommendations)}")
        
        # Show first recommendation explanation
        if 'xai' in workflow_result['steps']:
            explanation = workflow_result['steps']['xai']['explanation']
            print(f"\n=== EXPLANATION ===")
            print(f"Natural Language: {explanation.get('natural_language_explanation')}")
            print(f"Confidence: {explanation.get('confidence'):.3f}")
    
    # Health check
    logger.info("Performing health check")
    health = await orchestrator.health_check()
    print("\n=== SYSTEM HEALTH ===")
    print(json.dumps(health, indent=2))
    
    # Test content generation
    logger.info("Testing content generation")
    gen_result = await orchestrator.execute_content_generation_workflow(
        sample_learner,
        'Machine Learning Basics',
        'quiz'
    )
    print("\n=== GENERATED CONTENT ===")
    print(json.dumps(gen_result, indent=2, default=str))
    
    logger.info("System execution completed successfully")


if __name__ == "__main__":
    asyncio.run(main())
