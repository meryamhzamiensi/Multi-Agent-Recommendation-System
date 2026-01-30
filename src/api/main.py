from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime
from sqlalchemy.orm import Session

# --- Database utils ---
from src.utils.database import get_db
from src.utils.repositories import StudentRepository, CourseRepository
from src.utils.database_models import Student, Course

app = FastAPI(
    title="Multi-Agent Generative Recommendation System",
    description="Explainable AI-powered personalized learning recommendations",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ================== Pydantic Models ==================

class StudentProfile(BaseModel):
    student_id: str
    name: str
    learning_style: str
    current_level: int
    interests: List[str]
    previous_courses: List[str] = []

class RecommendationRequest(BaseModel):
    student_id: str
    num_recommendations: int = 3
    include_explanation: bool = True

class ContentRequest(BaseModel):
    student_id: str
    course_id: str

class NotInterestedRequest(BaseModel):
    student_id: str
    course_id: str

# ================== Agents / Logic ==================

class ProfilingAgent:
    @staticmethod
    def get_profile(student_id: str, db: Session):
        student = StudentRepository.get_by_id(db, student_id)
        if student:
            return {
                "student_id": student.student_id,
                "name": student.name,
                "learning_style": student.learning_style,
                "current_level": student.current_level,
                "interests": student.interests or [],
                "previous_courses": []
            }
        # fallback mock
        return {
            "student_id": student_id,
            "name": f"Demo Student {student_id}",
            "learning_style": "visual",
            "current_level": 1,
            "interests": ["python", "data science"],
            "previous_courses": []
        }

class RecommendationAgent:
    @staticmethod
    def recommend(student_profile: dict, num_recommendations: int = 3, db: Session = None):
        courses = CourseRepository.get_all(db=db, limit=50)
        courses = [c for c in courses if c.course_id not in student_profile.get("previous_courses", [])]
        scored = []
        for c in courses:
            score = 0.5
            for interest in student_profile.get("interests", []):
                if interest.lower() in c.title.lower():
                    score += 0.1
            scored.append({
                "content_id": c.course_id,
                "title": c.title,
                "score": min(score, 0.99)
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:num_recommendations]

class XAI_Agent:
    @staticmethod
    def explain(rec: dict, profile: dict):
        return {
            "reasoning": f"Recommended {rec['title']} based on interests: {', '.join(profile.get('interests', []))}",
            "confidence": rec.get("score", 0.8)
        }

class ContentGeneratorAgent:
    @staticmethod
    def generate(student_id: str, course: Course):
        # Placeholder RAG + LLaMA3 logic
        # Should return structured dict: intro, lessons, quiz, score, xai
        return {
            "intro": f"This course '{course.title}' is tailored for student {student_id}.",
            "lessons": [
                {"title": "Lesson 1", "content": "Introduction to core concepts."},
                {"title": "Lesson 2", "content": "Advanced topics with exercises."}
            ],
            "quiz": [
                {"q": "What is X?", "choices": ["A", "B", "C"], "answer": "A"},
                {"q": "Explain Y", "choices": ["Yes", "No"], "answer": "Yes"}
            ],
            "score": 0.85,
            "xai": {"reasoning": "Generated based on student interests and level.", "confidence": 0.9}
        }

# ================== Endpoints ==================

@app.get("/")
def root():
    return {"message": "Multi-Agent Recommendation System running"}

@app.get("/api/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat(), "agents": ["profiling", "recommendation", "xai"]}

@app.get("/api/profiles")
def get_all_profiles(db: Session = Depends(get_db)):
    students = StudentRepository.get_all(db, skip=0, limit=100)
    return {
        "students": [
            {
                "student_id": s.student_id,
                "name": s.name,
                "learning_style": s.learning_style,
                "current_level": s.current_level,
                "interests": s.interests or [],
                "previous_courses": []
            } for s in students
        ]
    }

@app.post("/api/profiles")
def create_student_profile(profile: StudentProfile, db: Session = Depends(get_db)):
    existing = StudentRepository.get_by_id(db, profile.student_id)
    if existing:
        existing.name = profile.name
        existing.learning_style = profile.learning_style
        existing.current_level = profile.current_level
        existing.interests = profile.interests
        db.commit()
        return {"message": "Profile updated", "profile": profile}
    student = Student(
        student_id=profile.student_id,
        name=profile.name,
        email=f"{profile.student_id}@example.com",
        learning_style=profile.learning_style,
        current_level=profile.current_level,
        interests=profile.interests
    )
    StudentRepository.create(db, student)
    return {"message": "Profile created", "profile": profile}

@app.post("/api/recommendations")
def get_recommendations(request: RecommendationRequest, db: Session = Depends(get_db)):
    profile = ProfilingAgent.get_profile(request.student_id, db)
    recommendations = RecommendationAgent.recommend(profile, request.num_recommendations, db)
    if request.include_explanation:
        for rec in recommendations:
            rec["explanation"] = XAI_Agent.explain(rec, profile)
    return {"status": "success", "student_id": request.student_id, "recommendations": recommendations}

@app.post("/api/content_generator")
def generate_content(request: ContentRequest, db: Session = Depends(get_db)):
    course = CourseRepository.get_by_id(db, request.course_id)
    if not course:
        raise HTTPException(status_code=404, detail="Course not found")
    content = ContentGeneratorAgent.generate(request.student_id, course)
    return {"status": "success", "content": content}

@app.post("/api/not_interested")
def mark_not_interested(request: NotInterestedRequest):
    return {"status": "success", "student_id": request.student_id, "course_id": request.course_id, "timestamp": datetime.now().isoformat()}

@app.get("/api/system/metrics")
def system_metrics():
    return {
        "uptime": "24h",
        "requests_count": 1234,
        "active_students": 42
    }
