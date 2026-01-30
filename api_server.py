"""
FastAPI Server for Multi-Agent Recommendation System
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from datetime import datetime
import uuid
import logging

from utils.db import get_db, SessionLocal, engine, Base
from src.utils.database_models import Student, Course, Recommendation
from repositories import StudentRepository, RecommendationRepository

# ============= Pydantic Models =============

class SimpleRecommendationRequest(BaseModel):
    student_id: str
    num_recommendations: int = 3

class RecommendationResponse(BaseModel):
    status: str
    recommendations: List[Dict[str, Any]]
    method: str = "hybrid"

# ============= FastAPI App =============

app = FastAPI(
    title="Multi-Agent Recommendation System API",
    version="1.0.0",
    docs_url="/docs",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging
logger = logging.getLogger("uvicorn")
logger.setLevel(logging.INFO)

# Initialize database
Base.metadata.create_all(bind=engine)

# ============= Endpoints =============

@app.get("/", tags=["Info"])
def root():
    return {
        "message": "Multi-Agent Recommendation System API",
        "version": "1.0.0",
        "endpoints": ["/docs", "/health", "/api/recommendations"]
    }

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/api/recommendations", response_model=RecommendationResponse, tags=["Recommendations"])
def get_recommendations_simple(
    request: SimpleRecommendationRequest,
    db: Session = Depends(get_db)
):
    """
    Simplified recommendation endpoint
    """
    logger.info(f"Recommendation request for student: {request.student_id}")

    student = StudentRepository.get_by_id(db, request.student_id)
    if not student:
        # Create mock student if not found
        student = Student(
            student_id=request.student_id,
            name=f"Demo Student {request.student_id}",
            email=f"{request.student_id}@example.com",
            learning_style="visual",
            current_level=1,
            interests=["python", "machine learning"]
        )
        StudentRepository.create(db, student)

    # Fetch all courses as available content
    courses = db.query(Course).all()
    if not courses:
        # Mock courses if empty
        courses = [
            Course(course_id="python_basics", title="Python Basics", difficulty_level=1),
            Course(course_id="ml_intro", title="Intro to Machine Learning", difficulty_level=2),
            Course(course_id="data_viz", title="Data Visualization", difficulty_level=1)
        ]
        for c in courses:
            db.add(c)
        db.commit()

    # Mock recommendation logic: top N courses
    recommendations = []
    for idx, course in enumerate(courses[:request.num_recommendations]):
        rec = {
            "recommendation_id": str(uuid.uuid4()),
            "content_id": course.course_id,
            "content_title": course.title,
            "recommendation_score": round(0.9 - idx * 0.05, 2),
            "reason": f"Recommended based on interests and skill level",
            "confidence": round(0.85 - idx * 0.05, 2)
        }
        recommendations.append(rec)

        # Save to DB
        db_rec = Recommendation(
            recommendation_id=rec["recommendation_id"],
            student_id=student.student_id,
            course_id=course.course_id,
            score=rec["recommendation_score"],
            reasoning=rec["reason"],
            explanation_method="mock",
            feature_importance={"skill_match": 0.5, "interest_match": 0.5}
        )
        RecommendationRepository.create(db, db_rec)

    return RecommendationResponse(
        status="success",
        recommendations=recommendations,
        method="mock"
    )

