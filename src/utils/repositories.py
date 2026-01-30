"""
Database repositories for querying data
"""

from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import List, Optional

from src.utils.database_models import (
    Student, Course, Interaction, Enrollment,
    StudentEmbedding, CourseEmbedding, Recommendation,
    GeneratedContent, LearningPath
)


class StudentRepository:
    """Repository for student operations"""
    
    @staticmethod
    def get_by_id(db: Session, student_id: str) -> Optional[Student]:
        return db.query(Student).filter(Student.student_id == student_id).first()
    
    @staticmethod
    def get_all(db: Session, skip: int = 0, limit: int = 100) -> List[Student]:
        return db.query(Student).offset(skip).limit(limit).all()
    
    @staticmethod
    def create(db: Session, student: Student) -> Student:
        db.add(student)
        db.commit()
        db.refresh(student)
        return student
    
    @staticmethod
    def get_by_interests(db: Session, interests: List[str]) -> List[Student]:
        """Find students with similar interests"""
        # Simplified search; can be improved with JSON functions
        return db.query(Student).all()


class CourseRepository:
    """Repository for course operations"""
    
    @staticmethod
    def get_by_id(db: Session, course_id: str) -> Optional[Course]:
        return db.query(Course).filter(Course.course_id == course_id).first()
    
    @staticmethod
    def get_all(db: Session, skip: int = 0, limit: int = 100) -> List[Course]:
        return db.query(Course).offset(skip).limit(limit).all()
    
    @staticmethod
    def get_by_difficulty(db: Session, difficulty: int) -> List[Course]:
        return db.query(Course).filter(Course.difficulty_level == difficulty).all()
    
    @staticmethod
    def get_by_category(db: Session, category: str) -> List[Course]:
        return db.query(Course).filter(Course.category == category).all()
    
    @staticmethod
    def create(db: Session, course: Course) -> Course:
        db.add(course)
        db.commit()
        db.refresh(course)
        return course


class InteractionRepository:
    """Repository for interaction operations"""
    
    @staticmethod
    def get_by_student(db: Session, student_id: str) -> List[Interaction]:
        return db.query(Interaction).filter(Interaction.student_id == student_id).all()
    
    @staticmethod
    def get_by_course(db: Session, course_id: str) -> List[Interaction]:
        return db.query(Interaction).filter(Interaction.course_id == course_id).all()
    
    @staticmethod
    def get_by_student_and_course(db: Session, student_id: str, course_id: str) -> List[Interaction]:
        return db.query(Interaction).filter(
            Interaction.student_id == student_id,
            Interaction.course_id == course_id
        ).all()
    
    @staticmethod
    def create(db: Session, interaction: Interaction) -> Interaction:
        db.add(interaction)
        db.commit()
        db.refresh(interaction)
        return interaction
    
    @staticmethod
    def get_stats(db: Session, student_id: str) -> dict:
        """Get interaction statistics for a student"""
        total = db.query(func.count(Interaction.id)).filter(
            Interaction.student_id == student_id
        ).scalar()
        
        courses = db.query(func.count(func.distinct(Interaction.course_id))).filter(
            Interaction.student_id == student_id
        ).scalar()
        
        return {"total_interactions": total, "unique_courses": courses}


class EnrollmentRepository:
    """Repository for enrollment operations"""
    
    @staticmethod
    def get_by_student(db: Session, student_id: str) -> List[Enrollment]:
        return db.query(Enrollment).filter(Enrollment.student_id == student_id).all()
    
    @staticmethod
    def get_by_course(db: Session, course_id: str) -> List[Enrollment]:
        return db.query(Enrollment).filter(Enrollment.course_id == course_id).all()
    
    @staticmethod
    def get_completed_by_student(db: Session, student_id: str) -> List[Enrollment]:
        return db.query(Enrollment).filter(
            Enrollment.student_id == student_id,
            Enrollment.status == "completed"
        ).all()
    
    @staticmethod
    def create(db: Session, enrollment: Enrollment) -> Enrollment:
        db.add(enrollment)
        db.commit()
        db.refresh(enrollment)
        return enrollment


class RecommendationRepository:
    """Repository for recommendation operations"""
    
    @staticmethod
    def get_by_student(db: Session, student_id: str) -> List[Recommendation]:
        return db.query(Recommendation).filter(Recommendation.student_id == student_id).all()
    
    @staticmethod
    def get_top_by_student(db: Session, student_id: str, limit: int = 5) -> List[Recommendation]:
        return db.query(Recommendation).filter(
            Recommendation.student_id == student_id
        ).order_by(Recommendation.score.desc()).limit(limit).all()
    
    @staticmethod
    def create(db: Session, recommendation: Recommendation) -> Recommendation:
        db.add(recommendation)
        db.commit()
        db.refresh(recommendation)
        return recommendation


class GeneratedContentRepository:
    """Repository for generated content operations"""
    
    @staticmethod
    def get_by_student(db: Session, student_id: str) -> List[GeneratedContent]:
        return db.query(GeneratedContent).filter(GeneratedContent.student_id == student_id).all()
    
    @staticmethod
    def create(db: Session, content: GeneratedContent) -> GeneratedContent:
        db.add(content)
        db.commit()
        db.refresh(content)
        return content


class LearningPathRepository:
    """Repository for learning path operations"""
    
    @staticmethod
    def get_by_student(db: Session, student_id: str) -> List[LearningPath]:
        return db.query(LearningPath).filter(LearningPath.student_id == student_id).all()
    
    @staticmethod
    def get_active_by_student(db: Session, student_id: str) -> Optional[LearningPath]:
        return db.query(LearningPath).filter(
            LearningPath.student_id == student_id,
            LearningPath.status == "active"
        ).first()
    
    @staticmethod
    def create(db: Session, path: LearningPath) -> LearningPath:
        db.add(path)
        db.commit()
        db.refresh(path)
        return path
