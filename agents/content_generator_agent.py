"""
Advanced Content Generator Agent - Personalized Learning Content Creation
"""
from typing import Dict, Any, List, Optional, Tuple, Generator
from datetime import datetime
import asyncio
import json
import re
from enum import Enum
from pydantic import BaseModel, Field
from agents.base_agent import BaseAgent, AgentMessage, MessageType
from utils.logger import setup_logger
from utils.embeddings import embedding_manager
from config import settings
from dataclasses import dataclass
import numpy as np


class ContentType(str, Enum):
    """Types of educational content"""
    QUIZ = "quiz"
    EXPLANATION = "explanation"
    EXERCISE = "exercise"
    SUMMARY = "summary"
    INTERACTIVE_MODULE = "interactive_module"
    ASSESSMENT = "assessment"
    PROJECT = "project"


class DifficultyLevel(str, Enum):
    """Difficulty levels based on Bloom's Taxonomy"""
    REMEMBER = "remember"
    UNDERSTAND = "understand"
    APPLY = "apply"
    ANALYZE = "analyze"
    EVALUATE = "evaluate"
    CREATE = "create"


class QuestionType(str, Enum):
    """Types of assessment questions"""
    MULTIPLE_CHOICE = "multiple_choice"
    TRUE_FALSE = "true_false"
    SHORT_ANSWER = "short_answer"
    ESSAY = "essay"
    MATCHING = "matching"
    FILL_BLANKS = "fill_in_blanks"
    DIAGRAM_LABELING = "diagram_labeling"
    SIMULATION = "simulation"
    CODING_EXERCISE = "coding_exercise"


@dataclass
class ContentMetrics:
    """Metrics for generated content"""
    readability_score: float
    cognitive_load: float
    estimated_time: int  # minutes
    engagement_potential: float
    accessibility_score: float


class ContentSpecification(BaseModel):
    """Specification for content generation"""
    topic: str
    learning_objectives: List[str]
    target_audience: Dict[str, Any]
    difficulty: DifficultyLevel
    content_type: ContentType
    estimated_duration: int = Field(ge=5, le=180)  # minutes
    prerequisites: List[str] = []
    key_concepts: List[str] = []
    assessment_criteria: Optional[Dict[str, Any]] = None
    style_adaptations: Dict[str, Any] = {}
    
    class Config:
        arbitrary_types_allowed = True


class ContentGeneratorAgent(BaseAgent):
    """
    Advanced AI-powered content generator for personalized learning
    
    Features:
    - Personalized content adaptation based on learner profiles
    - Multi-format content generation (text, interactive, multimedia)
    - Cognitive load optimization
    - Learning style adaptation (VARK model)
    - RAG-enhanced content creation
    - Quality assessment and validation
    """
    
    def __init__(self):
        super().__init__(
            name=settings.CONTENT_GENERATOR_NAME,
            role="AI-Powered Personalized Content Generation & Adaptation",
            capabilities=[
                "quiz_generation",
                "explanation_creation", 
                "exercise_design",
                "summary_generation",
                "interactive_content",
                "assessment_creation",
                "content_adaptation",
                "quality_assessment",
                "cognitive_load_optimization"
            ]
        )
        
        self.generator_logger = setup_logger("ContentGenerator")
        
        # Knowledge base for RAG
        self.knowledge_base = self._initialize_knowledge_base()
        
        # Content templates and patterns
        self.templates = self._load_templates()
        
        # Performance tracking
        self.content_metrics = {
            "total_generated": 0,
            "by_type": {},
            "avg_quality_score": 0,
            "adaptation_success_rate": 0
        }
        
        # Register message handlers
        self.register_handler(MessageType.REQUEST, self._handle_content_request)
        self.register_handler(MessageType.BROADCAST, self._handle_broadcast)
        
        self.generator_logger.info("🚀 Advanced Content Generator initialized")
    
    async def act(self, message: AgentMessage) -> AgentMessage:
        """
        Main action method with comprehensive content generation
        
        Supported actions:
        - 'generate_content': Comprehensive content generation
        - 'generate_quiz': Assessment generation
        - 'generate_explanation': Concept explanation
        - 'generate_exercise': Practice exercise
        - 'generate_summary': Content summarization
        - 'adapt_content': Adapt existing content
        - 'validate_content': Quality assessment
        - 'plan_learning_module': Complete module planning
        """
        try:
            self.status = "processing"
            action = message.content.get('action')
            
            self.generator_logger.info(f"🎨 Processing content action: {action}")
            
            # Enhanced routing with validation
            action_handlers = {
                'generate_content': self.generate_comprehensive_content,
                'generate_quiz': self.generate_adaptive_quiz,
                'generate_explanation': self.generate_explanation_with_context,
                'generate_exercise': self.generate_practice_exercise,
                'generate_summary': self.generate_intelligent_summary,
                'adapt_content': self.adapt_content_to_learner,
                'validate_content': self.validate_content_quality,
                'plan_learning_module': self.plan_learning_module,
                'get_content_metrics': self.analyze_content_metrics,
                'batch_generate': self.batch_generate_content
            }
            
            if action in action_handlers:
                result = await action_handlers[action](**message.content)
            else:
                result = {
                    "status": "error",
                    "message": f"Unknown action: {action}",
                    "available_actions": list(action_handlers.keys()),
                    "timestamp": datetime.now().isoformat()
                }
            
            # Create enhanced response
            response = AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content=result,
                message_type=MessageType.RESPONSE,
                timestamp=datetime.now(),
                priority=3 if "error" in result else 1
            )
            
            # Update metrics
            if "error" not in result:
                self.content_metrics["total_generated"] += 1
                content_type = result.get("content_type", "unknown")
                self.content_metrics["by_type"][content_type] = \
                    self.content_metrics["by_type"].get(content_type, 0) + 1
            
            self.generator_logger.info(f"✅ Action '{action}' completed")
            self.status = "idle"
            
            return response
            
        except Exception as e:
            self.generator_logger.error(f"❌ Error in content generation: {str(e)}")
            self.status = "error"
            
            return AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content={
                    "status": "error",
                    "error": str(e),
                    "action": message.content.get('action'),
                    "timestamp": datetime.now().isoformat()
                },
                message_type=MessageType.ERROR,
                priority=5
            )
    
    async def generate_comprehensive_content(
        self,
        specification: Dict[str, Any],
        learner_profile: Dict[str, Any],
        context: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Generate comprehensive learning content
        
        Args:
            specification: ContentSpecification-like dict
            learner_profile: Complete learner profile
            context: Additional context (prerequisites, related content)
        
        Returns:
            Complete learning module with assessments
        """
        self.generator_logger.info(f"📚 Generating content for: {specification.get('topic')}")
        
        # Parse specification
        content_spec = self._parse_specification(specification)
        
        # Analyze learner profile
        learner_analysis = self._analyze_learner_for_content(learner_profile)
        
        # Generate content components
        components = await self._generate_content_components(
            content_spec, 
            learner_analysis,
            context
        )
        
        # Assemble complete module
        module = self._assemble_learning_module(
            content_spec, 
            components, 
            learner_analysis
        )
        
        # Calculate metrics
        metrics = self._calculate_content_metrics(module, learner_analysis)
        
        # Save to memory
        content_id = f"content_{datetime.now().timestamp()}"
        self.save_to_memory(content_id, {
            "module": module,
            "specification": content_spec.dict(),
            "learner_profile": learner_profile,
            "metrics": metrics,
            "generated_at": datetime.now()
        })
        
        self.generator_logger.info(f"✅ Generated module with {len(components)} components")
        
        return {
            "status": "success",
            "content_id": content_id,
            "content_type": content_spec.content_type.value,
            "module": module,
            "metrics": metrics,
            "adaptations_applied": learner_analysis.get('adaptations', []),
            "estimated_learning_time": metrics.estimated_time,
            "quality_score": metrics.engagement_potential
        }
    
    async def generate_adaptive_quiz(
        self,
        topic: str,
        learner_profile: Dict[str, Any],
        difficulty: DifficultyLevel = DifficultyLevel.APPLY,
        num_questions: int = 10,
        question_types: Optional[List[QuestionType]] = None
    ) -> Dict[str, Any]:
        """
        Generate adaptive quiz based on learner profile
        
        Uses:
        - Difficulty progression
        - Learning style adaptation
        - Knowledge gap targeting
        - Cognitive load optimization
        """
        self.generator_logger.info(f"📝 Generating {difficulty.value} quiz on '{topic}'")
        
        # Analyze learner
        learner_analysis = self._analyze_learner_for_content(learner_profile)
        
        # Determine optimal question types
        if not question_types:
            question_types = self._select_question_types(
                learner_analysis['learning_style'],
                difficulty
            )
        
        # Generate questions
        questions = []
        question_difficulties = self._distribute_difficulties(difficulty, num_questions)
        
        for i, q_difficulty in enumerate(question_difficulties):
            question = await self._generate_single_question(
                topic=topic,
                difficulty=q_difficulty,
                question_type=question_types[i % len(question_types)],
                learner_profile=learner_profile,
                context={"question_number": i + 1, "total_questions": num_questions}
            )
            questions.append(question)
        
        # Create quiz structure
        quiz = {
            "quiz_id": f"quiz_{datetime.now().timestamp()}",
            "topic": topic,
            "learning_objectives": self._extract_learning_objectives(topic),
            "difficulty_profile": difficulty.value,
            "questions": questions,
            "metadata": {
                "total_points": sum(q.get('points', 1) for q in questions),
                "estimated_time": sum(q.get('estimated_time', 2) for q in questions),
                "adaptive_features": {
                    "difficulty_progression": [q['difficulty'].value for q in questions],
                    "style_adaptation": learner_analysis['learning_style'],
                    "personalization_score": self._calculate_personalization_score(
                        questions, learner_profile
                    )
                }
            },
            "instructions": self._generate_quiz_instructions(
                learner_analysis['learning_style'],
                difficulty
            ),
            "scoring_rubric": self._generate_scoring_rubric(difficulty)
        }
        
        # Quality check
        quiz_quality = self._assess_quiz_quality(quiz, learner_profile)
        
        return {
            "status": "success",
            "quiz": quiz,
            "quality_assessment": quiz_quality,
            "recommendations": self._generate_quiz_recommendations(quiz, learner_profile)
        }
    
    async def generate_explanation_with_context(
        self,
        topic: str,
        learner_profile: Dict[str, Any],
        context: Dict[str, Any],
        explanation_type: str = "detailed"
    ) -> Dict[str, Any]:
        """
        Generate contextual explanation with knowledge integration
        
        Features:
        - Prerequisite review
        - Multiple representations
        - Real-world examples
        - Common misconceptions
        - Progressive disclosure
        """
        self.generator_logger.info(f"💡 Generating {explanation_type} explanation for '{topic}'")
        
        # Retrieve relevant knowledge
        knowledge_context = await self._retrieve_knowledge_context(topic, context)
        
        # Analyze learner
        learner_analysis = self._analyze_learner_for_content(learner_profile)
        
        # Generate explanation
        explanation = await self._generate_ai_explanation(
            topic=topic,
            learner_level=learner_analysis['skill_level'],
            learning_style=learner_analysis['learning_style'],
            context=knowledge_context,
            explanation_type=explanation_type
        )
        
        # Enhance with multimedia
        enhanced_explanation = self._enhance_with_multimedia(
            explanation, 
            learner_analysis['learning_style']
        )
        
        # Add interactive elements
        if explanation_type in ["detailed", "interactive"]:
            enhanced_explanation = self._add_interactive_elements(
                enhanced_explanation,
                learner_profile
            )
        
        # Create comprehensive explanation
        result = {
            "explanation_id": f"expl_{datetime.now().timestamp()}",
            "topic": topic,
            "content": enhanced_explanation,
            "pedagogical_features": {
                "scaffolding_level": learner_analysis['scaffolding_needed'],
                "multiple_representations": self._get_multiple_representations(topic),
                "examples_count": len(enhanced_explanation.get('examples', [])),
                "misconceptions_addressed": enhanced_explanation.get('misconceptions', []),
                "prerequisites_covered": knowledge_context.get('prerequisites', [])
            },
            "learner_adaptations": {
                "style_adapted": learner_analysis['learning_style'],
                "complexity_level": learner_analysis['skill_level'],
                "attention_considerations": learner_analysis.get('attention_span', 'medium')
            },
            "metadata": {
                "word_count": len(enhanced_explanation.get('text', '').split()),
                "readability_score": self._calculate_readability(enhanced_explanation),
                "estimated_study_time": self._estimate_study_time(enhanced_explanation),
                "retention_aids": enhanced_explanation.get('retention_aids', [])
            }
        }
        
        return {
            "status": "success",
            "explanation": result,
            "quality_metrics": self._assess_explanation_quality(result, learner_profile)
        }
    
    async def generate_practice_exercise(
        self,
        topic: str,
        learner_profile: Dict[str, Any],
        difficulty: DifficultyLevel = DifficultyLevel.APPLY,
        exercise_type: str = "structured"
    ) -> Dict[str, Any]:
        """
        Generate personalized practice exercise
        
        Types:
        - structured: Step-by-step guidance
        - open_ended: Creative problem solving
        - debugging: Error identification
        - optimization: Efficiency improvement
        - reflection: Metacognitive exercises
        """
        self.generator_logger.info(f"🏋️ Generating {exercise_type} exercise on '{topic}'")
        
        # Analyze learner
        learner_analysis = self._analyze_learner_for_content(learner_profile)
        
        # Generate exercise based on type
        exercise_generators = {
            "structured": self._generate_structured_exercise,
            "open_ended": self._generate_open_ended_exercise,
            "debugging": self._generate_debugging_exercise,
            "optimization": self._generate_optimization_exercise,
            "reflection": self._generate_reflection_exercise
        }
        
        generator = exercise_generators.get(exercise_type, self._generate_structured_exercise)
        exercise = await generator(topic, difficulty, learner_analysis)
        
        # Add hints and feedback
        exercise = self._add_scaffolding(exercise, learner_analysis)
        
        # Create solution guide
        solution_guide = self._generate_solution_guide(exercise, learner_analysis)
        
        return {
            "status": "success",
            "exercise": {
                "exercise_id": f"ex_{datetime.now().timestamp()}",
                "topic": topic,
                "type": exercise_type,
                "difficulty": difficulty.value,
                "content": exercise,
                "hints": exercise.get('hints', []),
                "estimated_completion_time": exercise.get('estimated_time', 20),
                "learning_objectives": self._extract_exercise_objectives(exercise)
            },
            "solution_guide": solution_guide,
            "adaptation_report": {
                "scaffolding_level": exercise.get('scaffolding_level', 'medium'),
                "hints_provided": len(exercise.get('hints', [])),
                "complexity_match": self._assess_complexity_match(exercise, learner_profile)
            }
        }
    
    async def generate_intelligent_summary(
        self,
        content: Dict[str, Any],
        learner_profile: Dict[str, Any],
        summary_type: str = "key_points"
    ) -> Dict[str, Any]:
        """
        Generate intelligent summaries with personalization
        
        Types:
        - key_points: Main concepts
        - hierarchical: Structured overview
        - comparative: Multiple perspectives
        - temporal: Chronological sequence
        - visual: Infographic summary
        """
        self.generator_logger.info(f"📋 Generating {summary_type} summary")
        
        # Analyze content
        content_analysis = self._analyze_content_structure(content)
        
        # Analyze learner
        learner_analysis = self._analyze_learner_for_content(learner_profile)
        
        # Generate summary based on type
        summary = await self._generate_ai_summary(
            content=content,
            summary_type=summary_type,
            learner_level=learner_analysis['skill_level'],
            learning_style=learner_analysis['learning_style']
        )
        
        # Personalize summary
        personalized_summary = self._personalize_summary(
            summary, 
            learner_analysis,
            summary_type
        )
        
        # Add review questions
        review_questions = self._generate_review_questions(personalized_summary, 3)
        
        return {
            "status": "success",
            "summary": {
                "summary_id": f"sum_{datetime.now().timestamp()}",
                "type": summary_type,
                "content": personalized_summary,
                "coverage_score": self._calculate_coverage(content, personalized_summary),
                "conciseness_score": self._calculate_conciseness(personalized_summary),
                "readability_level": self._assess_readability_level(personalized_summary),
                "retention_aids": personalized_summary.get('retention_aids', [])
            },
            "review_questions": review_questions,
            "usage_recommendations": self._generate_summary_usage_recommendations(
                personalized_summary, learner_profile
            )
        }
    
    async def adapt_content_to_learner(
        self,
        content: Dict[str, Any],
        learner_profile: Dict[str, Any],
        adaptation_type: str = "full"
    ) -> Dict[str, Any]:
        """
        Adapt existing content to specific learner
        
        Adaptation types:
        - difficulty: Adjust complexity
        - style: Change presentation format
        - pace: Modify learning speed
        - accessibility: Improve accessibility
        - engagement: Increase interactivity
        - full: All adaptations
        """
        self.generator_logger.info(f"🔄 Adapting content ({adaptation_type} adaptation)")
        
        # Analyze content
        content_analysis = self._analyze_content_for_adaptation(content)
        
        # Analyze learner
        learner_analysis = self._analyze_learner_for_content(learner_profile)
        
        # Apply adaptations
        adaptations_applied = []
        adapted_content = content.copy()
        
        if adaptation_type in ["difficulty", "full"]:
            adapted_content = self._adapt_difficulty(
                adapted_content, 
                learner_analysis['skill_level']
            )
            adaptations_applied.append("difficulty")
        
        if adaptation_type in ["style", "full"]:
            adapted_content = self._adapt_learning_style(
                adapted_content,
                learner_analysis['learning_style']
            )
            adaptations_applied.append("style")
        
        if adaptation_type in ["pace", "full"]:
            adapted_content = self._adapt_pace(
                adapted_content,
                learner_analysis['learning_pace']
            )
            adaptations_applied.append("pace")
        
        if adaptation_type in ["accessibility", "full"]:
            adapted_content = self._enhance_accessibility(adapted_content)
            adaptations_applied.append("accessibility")
        
        if adaptation_type in ["engagement", "full"]:
            adapted_content = self._increase_engagement(adapted_content, learner_profile)
            adaptations_applied.append("engagement")
        
        # Quality check
        adaptation_quality = self._assess_adaptation_quality(
            content, 
            adapted_content, 
            learner_profile
        )
        
        return {
            "status": "success",
            "original_content_id": content.get('content_id'),
            "adapted_content": adapted_content,
            "adaptations_applied": adaptations_applied,
            "adaptation_report": {
                "quality_score": adaptation_quality.get('overall_score', 0),
                "improvement_areas": adaptation_quality.get('improvement_areas', []),
                "preserved_elements": adaptation_quality.get('preserved_elements', []),
                "learner_fit_score": self._calculate_learner_fit(adapted_content, learner_profile)
            }
        }
    
    async def validate_content_quality(
        self,
        content: Dict[str, Any],
        validation_criteria: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive content quality validation
        
        Checks:
        - Pedagogical soundness
        - Factual accuracy
        - Language quality
        - Accessibility compliance
        - Engagement potential
        - Cognitive load appropriateness
        """
        self.generator_logger.info("🔍 Validating content quality")
        
        # Default criteria
        criteria = validation_criteria or {
            "pedagogical": True,
            "factual": True,
            "language": True,
            "accessibility": True,
            "engagement": True,
            "cognitive_load": True
        }
        
        validation_results = {}
        
        if criteria.get("pedagogical", True):
            validation_results["pedagogical"] = self._validate_pedagogical_soundness(content)
        
        if criteria.get("factual", True):
            validation_results["factual"] = await self._validate_factual_accuracy(content)
        
        if criteria.get("language", True):
            validation_results["language"] = self._validate_language_quality(content)
        
        if criteria.get("accessibility", True):
            validation_results["accessibility"] = self._validate_accessibility(content)
        
        if criteria.get("engagement", True):
            validation_results["engagement"] = self._assess_engagement_potential(content)
        
        if criteria.get("cognitive_load", True):
            validation_results["cognitive_load"] = self._assess_cognitive_load(content)
        
        # Calculate overall score
        scores = [r.get('score', 0) for r in validation_results.values() if 'score' in r]
        overall_score = sum(scores) / len(scores) if scores else 0
        
        return {
            "status": "success",
            "content_id": content.get('content_id', 'unknown'),
            "validation_results": validation_results,
            "overall_score": overall_score,
            "quality_level": self._determine_quality_level(overall_score),
            "recommendations": self._generate_validation_recommendations(validation_results),
            "passing_status": overall_score >= 0.7
        }
    
    async def plan_learning_module(
        self,
        topic: str,
        target_learners: List[Dict[str, Any]],
        duration_hours: int = 8,
        module_type: str = "comprehensive"
    ) -> Dict[str, Any]:
        """
        Plan complete learning module with progression
        
        Module types:
        - introductory: Basic concepts
        - intermediate: Applied knowledge
        - advanced: Specialized topics
        - comprehensive: Complete coverage
        - workshop: Hands-on focus
        """
        self.generator_logger.info(f"📅 Planning {module_type} module for '{topic}'")
        
        # Analyze target audience
        audience_analysis = self._analyze_target_audience(target_learners)
        
        # Design module structure
        module_structure = self._design_module_structure(
            topic=topic,
            audience=audience_analysis,
            duration=duration_hours,
            module_type=module_type
        )
        
        # Create learning path
        learning_path = self._create_learning_path(module_structure, audience_analysis)
        
        # Generate assessment plan
        assessment_plan = self._generate_assessment_plan(module_structure, audience_analysis)
        
        # Estimate resources
        resource_requirements = self._estimate_resource_requirements(module_structure)
        
        return {
            "status": "success",
            "module_plan": {
                "module_id": f"module_plan_{datetime.now().timestamp()}",
                "topic": topic,
                "type": module_type,
                "duration_hours": duration_hours,
                "target_audience": audience_analysis['summary'],
                "structure": module_structure,
                "learning_path": learning_path,
                "assessment_plan": assessment_plan,
                "resource_requirements": resource_requirements,
                "pedagogical_approach": self._determine_pedagogical_approach(audience_analysis),
                "estimated_effort_hours": self._estimate_development_effort(module_structure)
            },
            "quality_indicators": {
                "coherence_score": self._assess_coherence(module_structure),
                "progression_quality": self._assess_progression(learning_path),
                "audience_match": self._calculate_audience_match(module_structure, audience_analysis),
                "flexibility_score": self._assess_flexibility(module_structure)
            }
        }
    
    async def analyze_content_metrics(
        self,
        content: Dict[str, Any],
        learner_profile: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Deep analysis of content metrics
        
        Metrics analyzed:
        - Cognitive load estimation
        - Learning effectiveness prediction
        - Engagement potential
        - Accessibility score
        - Personalization potential
        - Knowledge retention prediction
        """
        self.generator_logger.info("📊 Analyzing content metrics")
        
        metrics = {}
        
        # Cognitive metrics
        metrics["cognitive_load"] = self._estimate_cognitive_load_detailed(content)
        
        # Engagement metrics
        metrics["engagement"] = self._calculate_engagement_metrics(content)
        
        # Learning effectiveness
        if learner_profile:
            metrics["effectiveness"] = self._predict_learning_effectiveness(content, learner_profile)
        
        # Accessibility
        metrics["accessibility"] = self._calculate_accessibility_score(content)
        
        # Personalization potential
        metrics["personalization_potential"] = self._assess_personalization_potential(content)
        
        # Knowledge retention
        metrics["retention_prediction"] = self._predict_knowledge_retention(content)
        
        # Overall quality
        metrics["overall_quality"] = self._calculate_overall_quality_score(metrics)
        
        return {
            "status": "success",
            "content_id": content.get('content_id', 'unknown'),
            "metrics": metrics,
            "interpretation": self._interpret_metrics(metrics),
            "recommendations": self._generate_metrics_recommendations(metrics)
        }
    
    async def batch_generate_content(
        self,
        specifications: List[Dict[str, Any]],
        learner_profile: Dict[str, Any],
        batch_size: int = 5
    ) -> Dict[str, Any]:
        """
        Batch generate content with parallel processing
        """
        self.generator_logger.info(f"⚡ Batch generating {len(specifications)} content items")
        
        results = []
        for i in range(0, len(specifications), batch_size):
            batch = specifications[i:i + batch_size]
            
            # Process batch in parallel
            batch_tasks = [
                self.generate_comprehensive_content(spec, learner_profile)
                for spec in batch
            ]
            
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            
            for spec, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    results.append({
                        "specification": spec,
                        "status": "error",
                        "error": str(result)
                    })
                else:
                    results.append({
                        "specification": spec,
                        "status": "success",
                        "result": result
                    })
        
        # Batch statistics
        successful = sum(1 for r in results if r["status"] == "success")
        
        return {
            "status": "success",
            "batch_id": f"batch_{datetime.now().timestamp()}",
            "results": results,
            "statistics": {
                "total": len(results),
                "successful": successful,
                "failed": len(results) - successful,
                "success_rate": successful / len(results) if results else 0,
                "avg_quality_score": np.mean([
                    r.get('result', {}).get('quality_score', 0) 
                    for r in results if r["status"] == "success"
                ]) if successful > 0 else 0
            }
        }
    
    # ========== PRIVATE HELPER METHODS ==========
    
    def _initialize_knowledge_base(self) -> Dict:
        """Initialize knowledge base for RAG"""
        return {
            "educational_resources": {},
            "content_patterns": {},
            "quality_templates": {},
            "pedagogical_principles": self._load_pedagogical_principles()
        }
    
    def _load_templates(self) -> Dict:
        """Load content generation templates"""
        templates = {
            "quiz": {
                "multiple_choice": self._template_multiple_choice,
                "true_false": self._template_true_false,
                "essay": self._template_essay
            },
            "explanation": {
                "visual": self._template_visual_explanation,
                "textual": self._template_textual_explanation,
                "interactive": self._template_interactive_explanation
            },
            "exercise": {
                "structured": self._template_structured_exercise,
                "problem_solving": self._template_problem_solving
            }
        }
        return templates
    
    def _parse_specification(self, spec_dict: Dict) -> ContentSpecification:
        """Parse content specification"""
        return ContentSpecification(**spec_dict)
    
    def _analyze_learner_for_content(self, learner_profile: Dict) -> Dict:
        """Analyze learner profile for content generation"""
        return {
            "learning_style": learner_profile.get('cognitive_profile', {}).get('learning_style', 'multimodal'),
            "skill_level": learner_profile.get('skill_profile', {}).get('current_level', 'intermediate'),
            "learning_pace": learner_profile.get('behavioral_profile', {}).get('preferred_learning_speed', 'normal'),
            "attention_span": learner_profile.get('cognitive_profile', {}).get('attention_span', 'medium'),
            "scaffolding_needed": self._determine_scaffolding_needs(learner_profile),
            "interests": learner_profile.get('interests_profile', {}).get('primary_interests', []),
            "motivation_level": learner_profile.get('behavioral_profile', {}).get('motivation_level', 'medium'),
            "adaptations": self._identify_required_adaptations(learner_profile)
        }
    
    async def _generate_content_components(
        self, 
        spec: ContentSpecification, 
        learner_analysis: Dict,
        context: Optional[Dict]
    ) -> List[Dict]:
        """Generate all content components"""
        components = []
        
        # Core explanation
        explanation = await self.generate_explanation_with_context(
            topic=spec.topic,
            learner_profile={"cognitive_profile": {"learning_style": learner_analysis["learning_style"]}},
            context=context or {},
            explanation_type="detailed"
        )
        components.append(explanation)
        
        # Practice exercises
        exercise = await self.generate_practice_exercise(
            topic=spec.topic,
            learner_profile={"skill_profile": {"current_level": learner_analysis["skill_level"]}},
            difficulty=self._map_difficulty(spec.difficulty),
            exercise_type="structured"
        )
        components.append(exercise)
        
        # Assessment
        if spec.content_type in [ContentType.QUIZ, ContentType.ASSESSMENT]:
            quiz = await self.generate_adaptive_quiz(
                topic=spec.topic,
                learner_profile={"cognitive_profile": {"learning_style": learner_analysis["learning_style"]}},
                difficulty=self._map_difficulty(spec.difficulty),
                num_questions=5
            )
            components.append(quiz)
        
        return components
    
    def _assemble_learning_module(
        self, 
        spec: ContentSpecification, 
        components: List[Dict],
        learner_analysis: Dict
    ) -> Dict:
        """Assemble components into learning module"""
        return {
            "module_id": f"module_{datetime.now().timestamp()}",
            "title": spec.topic,
            "learning_objectives": spec.learning_objectives,
            "target_level": spec.difficulty.value,
            "components": components,
            "progression": self._create_progression_sequence(components, learner_analysis),
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "component_count": len(components),
                "estimated_total_time": sum(
                    comp.get('estimated_time', 0) 
                    for comp in components if 'estimated_time' in comp
                ),
                "adaptation_summary": learner_analysis.get('adaptations', [])
            }
        }
    
    def _calculate_content_metrics(self, module: Dict, learner_analysis: Dict) -> ContentMetrics:
        """Calculate comprehensive content metrics"""
        return ContentMetrics(
            readability_score=self._calculate_readability_score(module),
            cognitive_load=self._estimate_module_cognitive_load(module, learner_analysis),
            estimated_time=self._estimate_total_time(module),
            engagement_potential=self._calculate_engagement_potential(module),
            accessibility_score=self._calculate_accessibility_score(module)
        )
    
    def _select_question_types(self, learning_style: str, difficulty: DifficultyLevel) -> List[QuestionType]:
        """Select optimal question types based on learning style and difficulty"""
        style_mapping = {
            "visual": [QuestionType.MULTIPLE_CHOICE, QuestionType.DIAGRAM_LABELING],
            "auditory": [QuestionType.SHORT_ANSWER, QuestionType.ESSAY],
            "kinesthetic": [QuestionType.SIMULATION, QuestionType.CODING_EXERCISE],
            "reading_writing": [QuestionType.ESSAY, QuestionType.SHORT_ANSWER],
            "multimodal": [QuestionType.MULTIPLE_CHOICE, QuestionType.SHORT_ANSWER, QuestionType.ESSAY]
        }
        
        base_types = style_mapping.get(learning_style, [QuestionType.MULTIPLE_CHOICE])
        
        # Adjust for difficulty
        if difficulty in [DifficultyLevel.EVALUATE, DifficultyLevel.CREATE]:
            base_types.append(QuestionType.ESSAY)
        
        return list(set(base_types))[:3]  # Limit to 3 types
    
    def _distribute_difficulties(self, target: DifficultyLevel, count: int) -> List[DifficultyLevel]:
        """Distribute difficulty levels for progressive assessment"""
        difficulties = []
        
        # Map difficulty to numeric value
        diff_map = {
            DifficultyLevel.REMEMBER: 1,
            DifficultyLevel.UNDERSTAND: 2,
            DifficultyLevel.APPLY: 3,
            DifficultyLevel.ANALYZE: 4,
            DifficultyLevel.EVALUATE: 5,
            DifficultyLevel.CREATE: 6
        }
        
        target_level = diff_map[target]
        
        # Create progression
        for i in range(count):
            if i == 0:
                # Start easier
                level = max(1, target_level - 1)
            elif i == count - 1:
                # End with challenge
                level = min(6, target_level + 1)
            else:
                # Progressive
                progression = (target_level - 1) / (count - 2)
                level = 1 + int(progression * (i - 1))
            
            # Convert back to DifficultyLevel
            for diff, val in diff_map.items():
                if val == level:
                    difficulties.append(diff)
                    break
        
        return difficulties
    
    async def _generate_single_question(
        self,
        topic: str,
        difficulty: DifficultyLevel,
        question_type: QuestionType,
        learner_profile: Dict,
        context: Dict
    ) -> Dict:
        """Generate a single question with all metadata"""
        # This would be implemented with actual LLM/RAG
        # Placeholder implementation
        question_text = f"{difficulty.value.capitalize()} question about {topic}"
        
        return {
            "question_id": f"q_{datetime.now().timestamp()}_{context['question_number']}",
            "text": question_text,
            "type": question_type.value,
            "difficulty": difficulty,
            "points": self._calculate_points(difficulty),
            "estimated_time": self._estimate_question_time(question_type, difficulty),
            "hints": self._generate_hints(topic, difficulty),
            "scoring_criteria": self._generate_scoring_criteria(question_type, difficulty),
            "metadata": {
                "blooms_taxonomy": difficulty.value,
                "cognitive_level": self._map_to_cognitive_level(difficulty),
                "knowledge_type": self._determine_knowledge_type(topic)
            }
        }
    
    def _calculate_points(self, difficulty: DifficultyLevel) -> int:
        """Calculate points based on difficulty"""
        points_map = {
            DifficultyLevel.REMEMBER: 1,
            DifficultyLevel.UNDERSTAND: 2,
            DifficultyLevel.APPLY: 3,
            DifficultyLevel.ANALYZE: 4,
            DifficultyLevel.EVALUATE: 5,
            DifficultyLevel.CREATE: 6
        }
        return points_map.get(difficulty, 2)
    
    def _estimate_question_time(self, question_type: QuestionType, difficulty: DifficultyLevel) -> int:
        """Estimate time to answer question"""
        base_times = {
            QuestionType.MULTIPLE_CHOICE: 1,
            QuestionType.TRUE_FALSE: 0.5,
            QuestionType.SHORT_ANSWER: 3,
            QuestionType.ESSAY: 10,
            QuestionType.CODING_EXERCISE: 15
        }
        
        base_time = base_times.get(question_type, 2)
        difficulty_multiplier = {
            DifficultyLevel.REMEMBER: 0.8,
            DifficultyLevel.UNDERSTAND: 1.0,
            DifficultyLevel.APPLY: 1.2,
            DifficultyLevel.ANALYZE: 1.5,
            DifficultyLevel.EVALUATE: 2.0,
            DifficultyLevel.CREATE: 2.5
        }
        
        return int(base_time * difficulty_multiplier.get(difficulty, 1.0))
    
    # Additional helper methods would be implemented here...
    # _extract_learning_objectives, _generate_hints, _map_to_cognitive_level, etc.
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report"""
        base_report = super().get_performance_report()
        
        base_report.update({
            "content_generation_metrics": {
                "total_content_generated": self.content_metrics["total_generated"],
                "content_by_type": self.content_metrics["by_type"],
                "avg_generation_time": self.performance_metrics["processing_time_total"] / 
                                      max(1, self.performance_metrics["messages_processed"]),
                "quality_trend": self.content_metrics["avg_quality_score"],
                "adaptation_success": self.content_metrics["adaptation_success_rate"]
            },
            "knowledge_base": {
                "resources_count": len(self.knowledge_base.get("educational_resources", {})),
                "templates_available": len(self.templates),
                "rag_enabled": bool(self.knowledge_base)
            }
        })
        
        return base_report


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    """Test the content generator"""
    import asyncio
    
    async def test_content_generation():
        generator = ContentGeneratorAgent()
        
        # Test data
        learner_profile = {
            "cognitive_profile": {
                "learning_style": "visual",
                "attention_span": "high"
            },
            "skill_profile": {
                "current_level": "intermediate",
                "confidence_score": 0.7
            },
            "interests_profile": {
                "primary_interests": ["machine_learning", "data_science"]
            }
        }
        
        # Test quiz generation
        message = AgentMessage(
            sender="orchestrator",
            receiver=generator.name,
            content={
                "action": "generate_quiz",
                "topic": "Neural Networks",
                "learner_profile": learner_profile,
                "difficulty": "apply",
                "num_questions": 5
            },
            message_type=MessageType.REQUEST
        )
        
        response = await generator.act(message)
        print("Quiz generated:", json.dumps(response.content, indent=2))
        
        # Get performance report
        print("\nPerformance Report:")
        print(json.dumps(generator.get_performance_report(), indent=2, default=str))
    
    # Run test
    asyncio.run(test_content_generation())