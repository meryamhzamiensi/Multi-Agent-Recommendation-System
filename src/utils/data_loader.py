"""
Dataset loaders for OULAD, EdNet, and Moodle logs
"""

import pandas as pd
import os
from typing import List, Dict
from src.utils.database import SessionLocal
from src.utils.database_models import Student, Course, Interaction, Enrollment
import uuid
from datetime import datetime, timedelta


class OULADLoader:
    """Loader for Open University Learning Analytics Dataset"""

    @staticmethod
    def load_students(csv_path: str):
        print(f"Loading OULAD students from {csv_path}...")
        db = SessionLocal()
        try:
            df = pd.read_csv(csv_path)
            for idx, row in df.iterrows():
                student_id = f"oulad_{row['id_student']}"
                email = f"student_{row['id_student']}_oulad@oulad.edu"
                
                existing = db.query(Student).filter(
                    (Student.student_id == student_id) | (Student.email == email)
                ).first()
                if existing:
                    continue

                student = Student(
                    student_id=student_id,
                    name=f"Student_{row['id_student']}",
                    email=email,
                    learning_style="unknown",
                    current_level=1,
                    interests=[]
                )
                db.add(student)

                if (idx + 1) % 1000 == 0:
                    db.commit()
                    print(f"  Loaded {idx + 1} students...")
            db.commit()
            print(f"✅ Loaded {len(df)} OULAD students")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading OULAD students: {e}")
        finally:
            db.close()

    @staticmethod
    def load_courses(csv_path: str):
        print(f"Loading OULAD courses from {csv_path}...")
        db = SessionLocal()
        try:
            df = pd.read_csv(csv_path)
            for idx, row in df.iterrows():
                course_id = f"oulad_{row['code']}"
                existing_course = db.query(Course).filter(Course.course_id == course_id).first()
                if existing_course:
                    continue

                course = Course(
                    course_id=course_id,
                    title=f"OULAD {row['code']}",
                    description=f"Open University course {row['code']}",
                    difficulty_level=3,
                    category="Online Learning",
                    prerequisites=[],
                    duration_hours=100
                )
                db.add(course)
            db.commit()
            print(f"✅ Loaded {len(df)} OULAD courses")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading OULAD courses: {e}")
        finally:
            db.close()

    @staticmethod
    def load_interactions(csv_path: str):
        print(f"Loading OULAD interactions from {csv_path}...")
        db = SessionLocal()
        try:
            df = pd.read_csv(csv_path, nrows=10000)  # Limit initial load
            for idx, row in df.iterrows():
                interaction = Interaction(
                    interaction_id=str(uuid.uuid4()),
                    student_id=f"oulad_{row['id_student']}",
                    course_id=f"oulad_{row['code']}",
                    interaction_type="page_view",
                    duration_seconds=int(row['sum_click']),
                    success=None
                )
                db.add(interaction)
                if (idx + 1) % 1000 == 0:
                    db.commit()
                    print(f"  Loaded {idx + 1} interactions...")
            db.commit()
            print(f"✅ Loaded OULAD interactions")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading OULAD interactions: {e}")
        finally:
            db.close()


class EdNetLoader:
    """Loader for EdNet dataset"""

    @staticmethod
    def load_students(csv_path: str):
        print(f"Loading EdNet students from {csv_path}...")
        db = SessionLocal()
        try:
            df = pd.read_csv(csv_path, nrows=5000)
            for idx, row in df.iterrows():
                student_id = f"ednet_{row['user_id']}"
                email = f"ednet_{row['user_id']}_ednet@ednet.edu"

                existing = db.query(Student).filter(
                    (Student.student_id == student_id) | (Student.email == email)
                ).first()
                if existing:
                    continue

                student = Student(
                    student_id=student_id,
                    name=f"EdNetStudent_{row['user_id']}",
                    email=email,
                    learning_style="unknown",
                    current_level=2,
                    interests=[]
                )
                db.add(student)
            db.commit()
            print(f"✅ Loaded EdNet students")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading EdNet students: {e}")
        finally:
            db.close()

    @staticmethod
    def load_interactions(csv_path: str):
        print(f"Loading EdNet interactions from {csv_path}...")
        db = SessionLocal()
        try:
            df = pd.read_csv(csv_path, nrows=5000)
            for idx, row in df.iterrows():
                interaction = Interaction(
                    interaction_id=str(uuid.uuid4()),
                    student_id=f"ednet_{row['user_id']}",
                    course_id=f"ednet_course_{row['content_id']}",
                    interaction_type="question_response",
                    duration_seconds=None,
                    success=bool(row.get('is_correct', False))
                )
                db.add(interaction)
            db.commit()
            print(f"✅ Loaded EdNet interactions")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading EdNet interactions: {e}")
        finally:
            db.close()


class MoodleLoader:
    """Loader for Moodle LMS logs"""

    @staticmethod
    def load_moodle_logs(csv_path: str):
        print(f"Loading Moodle logs from {csv_path}...")
        db = SessionLocal()
        try:
            df = pd.read_csv(csv_path)
            for idx, row in df.iterrows():
                student_id = f"moodle_{row.get('userid', idx)}"
                email = f"moodle_{row.get('userid', idx)}@moodle.edu"

                if not db.query(Student).filter(
                    (Student.student_id == student_id) | (Student.email == email)
                ).first():
                    student = Student(
                        student_id=student_id,
                        name=f"MoodleUser_{row.get('userid', idx)}",
                        email=email,
                        learning_style="unknown",
                        current_level=1,
                        interests=[]
                    )
                    db.add(student)

                course_id = f"moodle_course_{row.get('courseid', idx)}"
                if not db.query(Course).filter(Course.course_id == course_id).first():
                    course = Course(
                        course_id=course_id,
                        title=f"Moodle Course {row.get('courseid', idx)}",
                        description="Moodle LMS Course",
                        difficulty_level=2,
                        category="LMS",
                        prerequisites=[],
                        duration_hours=40
                    )
                    db.add(course)

                interaction = Interaction(
                    interaction_id=str(uuid.uuid4()),
                    student_id=student_id,
                    course_id=course_id,
                    interaction_type=row.get('action', 'unknown'),
                    duration_seconds=None,
                    success=None
                )
                db.add(interaction)

                if (idx + 1) % 500 == 0:
                    db.commit()
                    print(f"  Loaded {idx + 1} Moodle logs...")
            db.commit()
            print(f"✅ Loaded Moodle logs")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading Moodle logs: {e}")
        finally:
            db.close()


class SampleDataLoader:
    """Generate sample data for testing"""

    @staticmethod
    def load_sample_data():
        print("Loading sample data for testing...")
        db = SessionLocal()
        try:
            # Sample students
            for i in range(1, 51):
                student_id = f"student_{i}"
                email = f"student_{i}_sample@example.com"
                if db.query(Student).filter((Student.student_id == student_id) | (Student.email == email)).first():
                    continue
                student = Student(
                    student_id=student_id,
                    name=f"Student {i}",
                    email=email,
                    learning_style=["visual", "auditory", "kinesthetic"][i % 3],
                    current_level=(i % 5) + 1,
                    interests=["Python", "AI", "Data Science"] if i % 2 == 0 else ["Web Development", "JavaScript"]
                )
                db.add(student)

            # Sample courses
            for i in range(1, 21):
                course_id = f"course_{i}"
                if db.query(Course).filter(Course.course_id == course_id).first():
                    continue
                course = Course(
                    course_id=course_id,
                    title=f"Course {i}: {['Python Basics', 'Web Development', 'Data Science', 'Machine Learning', 'Advanced AI'][i % 5]}",
                    description=f"Sample course {i}",
                    difficulty_level=(i % 5) + 1,
                    category=["Programming", "Data Science", "Web", "AI/ML"][i % 4],
                    prerequisites=[f"course_{j}" for j in range(max(0, i-2), i)],
                    duration_hours=20 + (i * 2)
                )
                db.add(course)

            db.commit()
            print("✅ Sample data loaded successfully")
        except Exception as e:
            db.rollback()
            print(f"❌ Error loading sample data: {e}")
        finally:
            db.close()


def load_all_datasets(oulad_path: str = None, ednet_path: str = None, moodle_path: str = None):
    print("\n" + "="*50)
    print("LOADING DATASETS")
    print("="*50 + "\n")

    if oulad_path and os.path.exists(oulad_path):
        OULADLoader.load_students(os.path.join(oulad_path, "studentInfo.csv"))
        OULADLoader.load_courses(os.path.join(oulad_path, "courses.csv"))
        OULADLoader.load_interactions(os.path.join(oulad_path, "studentVle.csv"))

    if ednet_path and os.path.exists(ednet_path):
        EdNetLoader.load_students(os.path.join(ednet_path, "users.csv"))
        EdNetLoader.load_interactions(os.path.join(ednet_path, "interactions.csv"))

    if moodle_path and os.path.exists(moodle_path):
        MoodleLoader.load_moodle_logs(os.path.join(moodle_path, "logs.csv"))

    SampleDataLoader.load_sample_data()
    print("\n" + "="*50)
    print("✅ ALL DATASETS LOADED SUCCESSFULLY")
    print("="*50 + "\n")


if __name__ == "__main__":
    from src.utils.database import init_db
    init_db()
    load_all_datasets()
