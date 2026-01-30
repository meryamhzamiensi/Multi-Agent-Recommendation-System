"""
Database initialization and connection management
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
# Ensure this points correctly
from src.utils.database_models import Base, Student, Course, Recommendation

# Database URL (SQLite for development)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/recommendations.db")

# Create engine
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
)

# Scoped session factory
SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False, bind=engine))

def init_db():
    """Initialize database - create all tables"""
    Base.metadata.create_all(bind=engine)
    print("✅ Database initialized successfully")

def get_db():
    """Dependency for FastAPI to get a DB session"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def close_db():
    """Dispose of engine"""
    engine.dispose()

# Run this file directly to initialize the database
if __name__ == "__main__":
    init_db()
