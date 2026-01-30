"""
Database utilities and ORM models
"""

from sqlalchemy import create_engine, Column, String, Integer, Float, DateTime, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from config import settings  # make sure settings.DATABASE_URL exists

# Create database engine
engine = create_engine(settings.DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class LearnerProfile(Base):
    """Learner profile model"""
    __tablename__ = "learner_profiles"
    
    id = Column(String, primary_key=True)
    learning_style = Column(String)
    skill_level = Column(String)
    interests = Column(JSON)
    learning_pace = Column(String)
    profile_embedding = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def init_db():
    """Initialize database tables"""
    Base.metadata.create_all(bind=engine)
    print("✅ Database initialized successfully")


def get_db():
    """Get database session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
