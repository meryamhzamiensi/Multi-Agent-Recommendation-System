"""
Data loader for OULAD, EdNet, and Moodle logs
"""
import pandas as pd
import json
import uuid
from typing import List, Dict, Any
import numpy as np
from utils.logger import setup_logger
from src.utils.database_models import Student, Course, Interaction  # Assurez-vous que les modèles sont corrects

class DataLoader:
    """Load and preprocess learning data"""
    
    def __init__(self):
        self.loader_logger = setup_logger("DataLoader")
    
    # ===================== LOAD REAL DATA =====================
    def load_oulad_data(self, filepath: str) -> Dict[str, Any]:
        self.loader_logger.info(f"Loading OULAD data from {filepath}")
        try:
            df = pd.read_csv(filepath)
            learners = []
            for _, row in df.iterrows():
                learner = {
                    'learner_id': str(row.get('id_student')),
                    'completion_rate': float(row.get('final_result', 0) == 'Pass'),
                    'avg_score': float(row.get('score', 0)) / 100 if row.get('score') else 0,
                    'total_interactions': int(row.get('sum_click', 0)),
                    'time_spent': int(row.get('time_spent', 0))
                }
                learners.append(learner)
            self.loader_logger.info(f"Loaded {len(learners)} learners from OULAD")
            return {'source': 'OULAD', 'learners': learners, 'total_records': len(df)}
        except Exception as e:
            self.loader_logger.error(f"Error loading OULAD: {str(e)}")
            return {'error': str(e)}
    
    def load_ednet_data(self, filepath: str) -> Dict[str, Any]:
        self.loader_logger.info(f"Loading EdNet data from {filepath}")
        try:
            interactions = []
            with open(filepath, 'r') as f:
                for line in f:
                    data = json.loads(line)
                    interactions.append({
                        'learner_id': data.get('user_id'),
                        'content_id': data.get('item_id'),
                        'interaction_type': data.get('action'),
                        'timestamp': data.get('timestamp'),
                        'score': data.get('score')
                    })
            self.loader_logger.info(f"Loaded {len(interactions)} interactions from EdNet")
            return {'source': 'EdNet', 'interactions': interactions, 'total_records': len(interactions)}
        except Exception as e:
            self.loader_logger.error(f"Error loading EdNet: {str(e)}")
            return {'error': str(e)}
    
    def load_moodle_logs(self, filepath: str) -> Dict[str, Any]:
        self.loader_logger.info(f"Loading Moodle logs from {filepath}")
        try:
            df = pd.read_csv(filepath)
            interactions = []
            for _, row in df.iterrows():
                interaction = {
                    'learner_id': str(row.get('userid')),
                    'content_id': str(row.get('courseid')),
                    'interaction_type': row.get('action'),
                    'timestamp': row.get('timecreated'),
                    'duration': int(row.get('timespent', 0))
                }
                interactions.append(interaction)
            self.loader_logger.info(f"Loaded {len(interactions)} interactions from Moodle")
            return {'source': 'Moodle', 'interactions': interactions, 'total_records': len(df)}
        except Exception as e:
            self.loader_logger.error(f"Error loading Moodle logs: {str(e)}")
            return {'error': str(e)}
    
    # ===================== SAMPLE DATA =====================
    def create_sample_learner(self, learner_id: str) -> Dict[str, Any]:
        return {
            'learner_id': learner_id,
            'completion_rate': np.random.uniform(0.5, 1.0),
            'avg_score': np.random.uniform(0.4, 0.95),
            'total_interactions': np.random.randint(10, 200),
            'time_spent': np.random.randint(60, 3600),
            'interests': ['machine learning', 'data science', 'AI'],
            'preferences': {
                'visual_materials': np.random.uniform(0, 1),
                'audio_materials': np.random.uniform(0, 1),
                'interactive_activities': np.random.uniform(0, 1),
                'reading_materials': np.random.uniform(0, 1)
            },
            'avg_duration': np.random.randint(15, 120)
        }
    
    def create_sample_content(self, content_id: str) -> Dict[str, Any]:
        learning_styles = ['visual', 'auditory', 'kinesthetic', 'reading-writing']
        difficulties = ['easy', 'medium', 'hard']
        content_types = ['tutorial', 'lecture', 'quiz', 'exercise', 'case_study']
        return {
            'id': content_id,
            'title': f'Content: {content_id}',
            'type': np.random.choice(content_types),
            'difficulty': np.random.choice(difficulties),
            'format': np.random.choice(learning_styles),
            'duration': np.random.randint(15, 120),
            'estimated_duration': np.random.randint(15, 60),
            'tags': ['machine learning', 'AI'],
            'quality_score': np.random.uniform(0.6, 1.0),
            'prerequisites': [],
            'description': f'Learning content about {content_id}'
        }
    
    def load_sample_data(self) -> Dict[str, Any]:
        """Load sample students, courses, and interactions"""
        students = []
        courses = []
        interactions = []
        
        # 50 students
        for i in range(50):
            students.append(Student(
                student_id=f"student_{i+1}",
                name=f"Student {i+1}",
                learning_style=np.random.choice(['visual', 'auditory', 'kinesthetic']),
                current_level=np.random.randint(1,6),
                interests=['Python', 'AI', 'Data Science']
            ))
        
        # 20 courses
        for i in range(20):
            courses.append(Course(
                course_id=f"course_{i+1}",
                name=f"Course {i+1}",
                difficulty=np.random.randint(1,6),
                category=np.random.choice(['Programming', 'Data Science', 'Web', 'AI/ML']),
                prerequisites=[]
            ))
        
        # 200+ interactions
        for i in range(200):
            interactions.append(Interaction(
                student_id=f"student_{i%50+1}",
                course_id=f"course_{i%20+1}",
                type="view",
                score=0.5 + (i % 50)/100
            ))
        
        return {
            'students': students,
            'courses': courses,
            'interactions': interactions
        }
