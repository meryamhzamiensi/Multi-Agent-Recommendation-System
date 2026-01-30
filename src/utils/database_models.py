from sqlalchemy import Column, String, Integer, Float, DateTime, Boolean, Text, JSON, func, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()

# -------------------- Core Models --------------------

class Student(Base):
    __tablename__ = "students"
    student_id = Column(String(50), primary_key=True)
    name = Column(String(100), nullable=False)
    email = Column(String(100), unique=True, nullable=False)
    learning_style = Column(String(50), default="visual")
    current_level = Column(Integer, default=1)
    interests = Column(JSON, default=lambda: [])
    previous_courses = Column(JSON, default=lambda: [])
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    interactions = relationship("Interaction", back_populates="student", cascade="all, delete-orphan")
    enrollments = relationship("Enrollment", back_populates="student", cascade="all, delete-orphan")
    recommendations = relationship("Recommendation", back_populates="student", cascade="all, delete-orphan")
    embeddings = relationship("StudentEmbedding", back_populates="student", cascade="all, delete-orphan")
    generated_contents = relationship("GeneratedContent", back_populates="student", cascade="all, delete-orphan")
    learning_paths = relationship("LearningPath", back_populates="student", cascade="all, delete-orphan")


class Course(Base):
    __tablename__ = "courses"
    course_id = Column(String(50), primary_key=True)
    title = Column(String(200), nullable=False)
    description = Column(Text)
    difficulty_level = Column(Integer, default=1)
    category = Column(String(100), default="General")
    prerequisites = Column(JSON, default=lambda: [])
    duration_hours = Column(Float, default=10.0)
    created_at = Column(DateTime, default=func.now())

    interactions = relationship("Interaction", back_populates="course", cascade="all, delete-orphan")
    enrollments = relationship("Enrollment", back_populates="course", cascade="all, delete-orphan")
    recommendations = relationship("Recommendation", back_populates="course")
    embeddings = relationship("CourseEmbedding", back_populates="course", cascade="all, delete-orphan")


class Interaction(Base):
    __tablename__ = "interactions"
    interaction_id = Column(String(50), primary_key=True)
    student_id = Column(String(50), ForeignKey("students.student_id", ondelete="CASCADE"))
    course_id = Column(String(50), ForeignKey("courses.course_id", ondelete="CASCADE"))
    interaction_type = Column(String(50))
    timestamp = Column(DateTime, default=func.now())
    duration_seconds = Column(Integer, default=0)
    success = Column(Boolean, default=False)
    score = Column(Float, default=0.0)

    student = relationship("Student", back_populates="interactions")
    course = relationship("Course", back_populates="interactions")


class Enrollment(Base):
    __tablename__ = "enrollments"
    enrollment_id = Column(String(50), primary_key=True)
    student_id = Column(String(50), ForeignKey("students.student_id", ondelete="CASCADE"))
    course_id = Column(String(50), ForeignKey("courses.course_id", ondelete="CASCADE"))
    enrollment_date = Column(DateTime, default=func.now())
    completion_date = Column(DateTime, nullable=True)
    final_score = Column(Float, default=0.0)
    status = Column(String(20), default="enrolled")

    student = relationship("Student", back_populates="enrollments")
    course = relationship("Course", back_populates="enrollments")


class Recommendation(Base):
    __tablename__ = "recommendations"
    recommendation_id = Column(String(50), primary_key=True)
    student_id = Column(String(50), ForeignKey("students.student_id", ondelete="CASCADE"))
    course_id = Column(String(50), ForeignKey("courses.course_id", ondelete="CASCADE"))
    score = Column(Float, nullable=False)
    reasoning = Column(Text)
    explanation_method = Column(String(50))
    feature_importance = Column(JSON, default=lambda: {})
    created_at = Column(DateTime, default=func.now())

    student = relationship("Student", back_populates="recommendations")
    course = relationship("Course", back_populates="recommendations")


# -------------------- Embedding Models --------------------

class StudentEmbedding(Base):
    __tablename__ = "student_embeddings"
    student_id = Column(String(50), ForeignKey("students.student_id", ondelete="CASCADE"), primary_key=True)
    embedding = Column(JSON, default=lambda: [])
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    student = relationship("Student", back_populates="embeddings")

class LearningPath(Base):
    __tablename__ = "learning_paths"
    path_id = Column(String(50), primary_key=True)
    student_id = Column(String(50), ForeignKey("students.student_id", ondelete="CASCADE"))
    courses = Column(JSON, default=lambda: [])  # Liste de course_id
    status = Column(String(20), default="active")  # active, completed, paused
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    student = relationship("Student", back_populates="learning_paths")


class CourseEmbedding(Base):
    __tablename__ = "course_embeddings"
    course_id = Column(String(50), ForeignKey("courses.course_id", ondelete="CASCADE"), primary_key=True)
    embedding = Column(JSON, default=lambda: [])
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    course = relationship("Course", back_populates="embeddings")


# -------------------- Generated Content --------------------

class GeneratedContent(Base):
    __tablename__ = "generated_contents"
    content_id = Column(String(50), primary_key=True)
    student_id = Column(String(50), ForeignKey("students.student_id", ondelete="CASCADE"))
    course_id = Column(String(50), ForeignKey("courses.course_id", ondelete="CASCADE"), nullable=True)
    content_type = Column(String(50))  # e.g., "recommendation_text", "hint", "summary"
    content = Column(Text)
    created_at = Column(DateTime, default=func.now())

    student = relationship("Student", back_populates="generated_contents")
    course = relationship("Course")
