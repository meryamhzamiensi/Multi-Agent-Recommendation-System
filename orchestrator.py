"""
Orchestrator - Advanced Multi-Agent System Coordinator
Features:
- Dynamic agent registration
- Circuit breaker pattern
- Retry with exponential backoff
- Workflow monitoring & metrics
- Distributed tracing
- Graceful shutdown
"""

import asyncio
import time
import json
from typing import Dict, Any, List, Optional, Callable, Set
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid
import functools

from agents.base_agent import AgentMessage, BaseAgent
from agents.profiling_agent import ProfilingAgent
from agents.path_planning_agent import PathPlanningAgent
from agents.content_generator_agent import ContentGeneratorAgent
from agents.recommendation_agent import RecommendationAgent
from multi_agent_recommendation.agents.xai_agent import XAIAgent
from utils.logger import setup_logger


class AgentStatus(Enum):
    """Agent status enumeration"""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class WorkflowStatus(Enum):
    """Workflow status enumeration"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class AgentMetadata:
    """Metadata for agent registration"""
    agent: BaseAgent
    status: AgentStatus = AgentStatus.HEALTHY
    failure_count: int = 0
    last_health_check: datetime = field(default_factory=datetime.now)
    response_time_avg: float = 0.0
    call_count: int = 0
    error_count: int = 0
    dependencies: Set[str] = field(default_factory=set)
    tags: Set[str] = field(default_factory=set)


@dataclass
class WorkflowExecution:
    """Workflow execution tracking"""
    workflow_id: str
    workflow_type: str
    status: WorkflowStatus
    start_time: datetime
    end_time: Optional[datetime] = None
    duration: Optional[float] = None
    steps: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


class CircuitBreaker:
    """Circuit breaker pattern implementation"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 60,
        half_open_max_attempts: int = 3
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_attempts = half_open_max_attempts
        
        self.state = "CLOSED"
        self.failure_count = 0
        self.last_failure_time = None
        self.half_open_attempts = 0
    
    def record_failure(self):
        """Record a failure"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            self.half_open_attempts = 0
    
    def record_success(self):
        """Record a success"""
        self.failure_count = 0
        self.half_open_attempts = 0
        self.state = "CLOSED"
    
    def can_execute(self) -> bool:
        """Check if execution is allowed"""
        if self.state == "CLOSED":
            return True
        elif self.state == "OPEN":
            # Check if recovery timeout has passed
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "HALF_OPEN"
                return True
            return False
        elif self.state == "HALF_OPEN":
            if self.half_open_attempts < self.half_open_max_attempts:
                self.half_open_attempts += 1
                return True
            return False
        return False


class Orchestrator:
    """
    Advanced orchestrator for multi-agent system
    
    Features:
    1. Dynamic agent registration and discovery
    2. Circuit breaker pattern for fault tolerance
    3. Retry with exponential backoff
    4. Distributed tracing for workflows
    5. Real-time monitoring and metrics
    6. Graceful shutdown
    7. Priority-based message routing
    8. Dependency resolution
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay: float = 0.1,
        timeout_seconds: float = 30.0,
        enable_tracing: bool = True
    ):
        self.logger = setup_logger("Orchestrator")
        self.metrics_logger = setup_logger("OrchestratorMetrics")
        
        # Configuration
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout_seconds = timeout_seconds
        self.enable_tracing = enable_tracing
        
        # Agent registry with metadata
        self.agents: Dict[str, AgentMetadata] = {}
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        
        # Workflow tracking
        self.active_workflows: Dict[str, WorkflowExecution] = {}
        self.workflow_history: List[WorkflowExecution] = []
        
        # Performance metrics
        self.metrics = {
            'total_messages': 0,
            'failed_messages': 0,
            'avg_response_time': 0.0,
            'workflows_completed': 0,
            'workflows_failed': 0
        }
        
        # Initialize core agents
        self._initialize_core_agents()
        
        # Setup graceful shutdown
        self._setup_shutdown_handler()
        
        self.logger.info(
            f"Orchestrator initialized with {len(self.agents)} agents, "
            f"max_retries={max_retries}, timeout={timeout_seconds}s"
        )
    
    def _initialize_core_agents(self):
        """Initialize core agents with metadata"""
        core_agents = {
            'profiling': ProfilingAgent(),
            'path_planning': PathPlanningAgent(),
            'content_generator': ContentGeneratorAgent(),
            'recommendation': RecommendationAgent(),
            'xai': XAIAgent()
        }
        
        agent_dependencies = {
            'profiling': set(),
            'path_planning': {'profiling'},
            'content_generator': {'profiling', 'path_planning'},
            'recommendation': {'profiling', 'path_planning'},
            'xai': {'profiling', 'recommendation'}
        }
        
        for name, agent in core_agents.items():
            self.register_agent(
                name=name,
                agent=agent,
                dependencies=agent_dependencies.get(name, set()),
                tags={'core'}
            )
    
    def register_agent(
        self,
        name: str,
        agent: BaseAgent,
        dependencies: Optional[Set[str]] = None,
        tags: Optional[Set[str]] = None
    ):
        """
        Register an agent with the orchestrator
        
        Args:
            name: Agent identifier
            agent: Agent instance
            dependencies: Set of agent names this agent depends on
            tags: Set of tags for categorization
        """
        if name in self.agents:
            self.logger.warning(f"Agent {name} already registered, updating")
        
        metadata = AgentMetadata(
            agent=agent,
            dependencies=dependencies or set(),
            tags=tags or set()
        )
        
        self.agents[name] = metadata
        self.circuit_breakers[name] = CircuitBreaker()
        
        self.logger.info(f"Registered agent: {name} with {len(dependencies or set())} dependencies")
    
    def unregister_agent(self, name: str):
        """Unregister an agent"""
        if name in self.agents:
            del self.agents[name]
            del self.circuit_breakers[name]
            self.logger.info(f"Unregistered agent: {name}")
    
    def get_agent(self, name: str) -> Optional[BaseAgent]:
        """Get agent by name"""
        metadata = self.agents.get(name)
        return metadata.agent if metadata else None
    
    def list_agents(self) -> List[Dict[str, Any]]:
        """List all registered agents"""
        return [
            {
                'name': name,
                'role': metadata.agent.role,
                'status': metadata.status.value,
                'dependencies': list(metadata.dependencies),
                'tags': list(metadata.tags),
                'metrics': {
                    'call_count': metadata.call_count,
                    'error_count': metadata.error_count,
                    'avg_response_time': metadata.response_time_avg
                }
            }
            for name, metadata in self.agents.items()
        ]
    
    async def _execute_with_retry(
        self,
        agent_name: str,
        message: AgentMessage,
        retry_count: int = 0
    ) -> AgentMessage:
        """
        Execute agent action with retry and circuit breaker
        
        Args:
            agent_name: Name of agent
            message: Message to send
            retry_count: Current retry attempt
            
        Returns:
            Agent response
        """
        metadata = self.agents.get(agent_name)
        circuit_breaker = self.circuit_breakers.get(agent_name)
        
        if not metadata or not circuit_breaker:
            return AgentMessage(
                sender="Orchestrator",
                receiver=message.sender,
                content={"error": f"Agent {agent_name} not found"},
                message_type="error"
            )
        
        # Check circuit breaker
        if not circuit_breaker.can_execute():
            return AgentMessage(
                sender="Orchestrator",
                receiver=message.sender,
                content={"error": f"Agent {agent_name} circuit breaker is open"},
                message_type="error"
            )
        
        # Check dependencies
        missing_deps = []
        for dep in metadata.dependencies:
            if dep not in self.agents:
                missing_deps.append(dep)
        
        if missing_deps:
            return AgentMessage(
                sender="Orchestrator",
                receiver=message.sender,
                content={
                    "error": f"Agent {agent_name} missing dependencies",
                    "missing_dependencies": missing_deps
                },
                message_type="error"
            )
        
        try:
            start_time = time.time()
            
            # Execute with timeout
            async with asyncio.timeout(self.timeout_seconds):
                response = await metadata.agent.act(message)
            
            # Update metrics
            end_time = time.time()
            duration = end_time - start_time
            
            metadata.call_count += 1
            metadata.response_time_avg = (
                (metadata.response_time_avg * (metadata.call_count - 1) + duration) / 
                metadata.call_count
            )
            
            circuit_breaker.record_success()
            metadata.status = AgentStatus.HEALTHY
            
            self.metrics['total_messages'] += 1
            
            # Log successful execution
            if duration > 1.0:  # Warn for slow responses
                self.logger.warning(
                    f"Slow response from {agent_name}: {duration:.2f}s"
                )
            
            return response
            
        except asyncio.TimeoutError:
            self.logger.error(f"Timeout from {agent_name} after {self.timeout_seconds}s")
            circuit_breaker.record_failure()
            metadata.error_count += 1
            
            if retry_count < self.max_retries:
                delay = self.retry_delay * (2 ** retry_count)  # Exponential backoff
                self.logger.info(f"Retrying {agent_name} in {delay:.2f}s (attempt {retry_count + 1})")
                await asyncio.sleep(delay)
                return await self._execute_with_retry(agent_name, message, retry_count + 1)
            
            metadata.status = AgentStatus.UNHEALTHY
            return AgentMessage(
                sender="Orchestrator",
                receiver=message.sender,
                content={
                    "error": f"Agent {agent_name} timeout after {self.max_retries} retries",
                    "agent": agent_name,
                    "retries": self.max_retries
                },
                message_type="error"
            )
            
        except Exception as e:
            self.logger.error(f"Error from {agent_name}: {str(e)}")
            circuit_breaker.record_failure()
            metadata.error_count += 1
            self.metrics['failed_messages'] += 1
            
            if retry_count < self.max_retries and not self._is_permanent_error(e):
                delay = self.retry_delay * (2 ** retry_count)
                self.logger.info(f"Retrying {agent_name} after error in {delay:.2f}s")
                await asyncio.sleep(delay)
                return await self._execute_with_retry(agent_name, message, retry_count + 1)
            
            metadata.status = AgentStatus.UNHEALTHY
            return AgentMessage(
                sender="Orchestrator",
                receiver=message.sender,
                content={
                    "error": f"Agent {agent_name} error: {str(e)}",
                    "agent": agent_name,
                    "retries": retry_count
                },
                message_type="error"
            )
    
    def _is_permanent_error(self, error: Exception) -> bool:
        """Check if error is permanent (should not retry)"""
        permanent_errors = [
            "ValidationError",
            "PermissionError",
            "AuthenticationError",
            "NotFoundError"
        ]
        
        error_type = error.__class__.__name__
        return any(permanent_error in error_type for permanent_error in permanent_errors)
    
    async def route_message(
        self,
        message: AgentMessage,
        trace_id: Optional[str] = None
    ) -> AgentMessage:
        """
        Route message to appropriate agent with tracing
        
        Args:
            message: Message to route
            trace_id: Distributed trace ID for correlation
            
        Returns:
            Response from agent
        """
        receiver_name = message.receiver.lower()
        
        if receiver_name not in self.agents:
            self.logger.warning(f"Unknown receiver: {receiver_name}")
            return AgentMessage(
                sender="Orchestrator",
                receiver=message.sender,
                content={"error": f"Unknown agent: {receiver_name}"},
                message_type="error"
            )
        
        # Add tracing if enabled
        if self.enable_tracing:
            trace_id = trace_id or str(uuid.uuid4())
            message.trace_id = trace_id
            message.parent_span_id = message.span_id
            message.span_id = str(uuid.uuid4())
            
            self.logger.info(
                f"Routing message with trace_id={trace_id}, "
                f"span_id={message.span_id} to {receiver_name}"
            )
        
        self.logger.info(f"Routing message to {receiver_name}")
        
        response = await self._execute_with_retry(receiver_name, message)
        
        # Update metrics
        self._update_metrics()
        
        return response
    
    async def execute_recommendation_workflow(
        self,
        learner_data: Dict[str, Any],
        available_content: List[Dict[str, Any]],
        workflow_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute complete recommendation workflow with monitoring
        
        Workflow:
        1. Profile learner (ProfilingAgent)
        2. Plan learning path (PathPlanningAgent)
        3. Get recommendations (RecommendationAgent)
        4. Explain recommendations (XAIAgent)
        5. Generate content (ContentGeneratorAgent)
        """
        workflow_id = workflow_id or f"workflow_{uuid.uuid4()}"
        
        workflow_execution = WorkflowExecution(
            workflow_id=workflow_id,
            workflow_type="recommendation",
            status=WorkflowStatus.RUNNING,
            start_time=datetime.now()
        )
        
        self.active_workflows[workflow_id] = workflow_execution
        
        self.logger.info(f"Starting recommendation workflow: {workflow_id}")
        
        try:
            # Create trace for entire workflow
            trace_id = str(uuid.uuid4())
            
            # Step 1: Profile Learner
            self.logger.info(f"[{workflow_id}] Step 1: Profiling learner")
            step_start = time.time()
            
            profile_msg = AgentMessage(
                sender="Orchestrator",
                receiver="profiling",
                content={
                    'action': 'profile_learner',
                    'learner_data': learner_data,
                    'workflow_id': workflow_id
                },
                message_type="request",
                trace_id=trace_id
            )
            
            profile_response = await self.route_message(profile_msg, trace_id)
            profile_data = profile_response.content.get('profile', {})
            
            workflow_execution.steps.append({
                'step': 'profiling',
                'duration': time.time() - step_start,
                'status': 'completed' if profile_response.message_type != 'error' else 'failed',
                'data': profile_response.content
            })
            
            if profile_response.message_type == 'error':
                raise Exception(f"Profiling failed: {profile_response.content.get('error')}")
            
            # Step 2: Plan Learning Path
            self.logger.info(f"[{workflow_id}] Step 2: Planning learning path")
            step_start = time.time()
            
            path_msg = AgentMessage(
                sender="Orchestrator",
                receiver="path_planning",
                content={
                    'action': 'plan_pathway',
                    'learner_profile': profile_data,
                    'available_content': available_content,
                    'learning_goal': learner_data.get('learning_goal'),
                    'workflow_id': workflow_id
                },
                message_type="request",
                trace_id=trace_id
            )
            
            path_response = await self.route_message(path_msg, trace_id)
            pathway_data = path_response.content.get('pathway', {})
            
            workflow_execution.steps.append({
                'step': 'path_planning',
                'duration': time.time() - step_start,
                'status': 'completed' if path_response.message_type != 'error' else 'failed',
                'data': path_response.content
            })
            
            if path_response.message_type == 'error':
                raise Exception(f"Path planning failed: {path_response.content.get('error')}")
            
            # Step 3: Get Recommendations
            self.logger.info(f"[{workflow_id}] Step 3: Generating recommendations")
            step_start = time.time()
            
            rec_msg = AgentMessage(
                sender="Orchestrator",
                receiver="recommendation",
                content={
                    'action': 'recommend',
                    'learner_profile': profile_data,
                    'learner_id': learner_data.get('learner_id'),
                    'available_content': available_content,
                    'num_recommendations': 5,
                    'workflow_id': workflow_id
                },
                message_type="request",
                trace_id=trace_id
            )
            
            rec_response = await self.route_message(rec_msg, trace_id)
            recommendations = rec_response.content.get('recommendations', [])
            
            workflow_execution.steps.append({
                'step': 'recommendations',
                'duration': time.time() - step_start,
                'status': 'completed' if rec_response.message_type != 'error' else 'failed',
                'data': rec_response.content
            })
            
            if rec_response.message_type == 'error':
                raise Exception(f"Recommendation failed: {rec_response.content.get('error')}")
            
            # Step 4: Generate Explanations (XAI)
            xai_explanations = []
            if recommendations:
                self.logger.info(f"[{workflow_id}] Step 4: Generating explanations")
                step_start = time.time()
                
                for i, rec in enumerate(recommendations[:3]):  # Limit to 3 explanations
                    xai_msg = AgentMessage(
                        sender="Orchestrator",
                        receiver="xai",
                        content={
                            'action': 'explain_recommendation',
                            'recommendation': rec,
                            'learner_profile': profile_data,
                            'workflow_id': workflow_id,
                            'recommendation_index': i
                        },
                        message_type="request",
                        trace_id=trace_id
                    )
                    
                    xai_response = await self.route_message(xai_msg, trace_id)
                    
                    if xai_response.message_type != 'error':
                        xai_explanations.append(xai_response.content)
                
                workflow_execution.steps.append({
                    'step': 'xai_explanations',
                    'duration': time.time() - step_start,
                    'status': 'completed',
                    'data': {'explanations_generated': len(xai_explanations)}
                })
            
            # Step 5: Generate Sample Content (Optional)
            sample_content = []
            if recommendations:
                self.logger.info(f"[{workflow_id}] Step 5: Generating sample content")
                step_start = time.time()
                
                # Generate content for first recommendation
                first_rec = recommendations[0]
                content_msg = AgentMessage(
                    sender="Orchestrator",
                    receiver="content_generator",
                    content={
                        'action': 'generate_explanation',
                        'topic': first_rec.get('title', 'Introduction'),
                        'learner_profile': profile_data,
                        'depth': 'beginner' if profile_data.get('skill_level', 0) < 0.5 else 'intermediate',
                        'workflow_id': workflow_id
                    },
                    message_type="request",
                    trace_id=trace_id
                )
                
                content_response = await self.route_message(content_msg, trace_id)
                
                if content_response.message_type != 'error':
                    sample_content.append(content_response.content)
                
                workflow_execution.steps.append({
                    'step': 'content_generation',
                    'duration': time.time() - step_start,
                    'status': 'completed',
                    'data': {'content_generated': len(sample_content)}
                })
            
            # Workflow completed successfully
            workflow_execution.status = WorkflowStatus.COMPLETED
            workflow_execution.end_time = datetime.now()
            workflow_execution.duration = (
                workflow_execution.end_time - workflow_execution.start_time
            ).total_seconds()
            
            result = {
                'workflow_id': workflow_id,
                'status': 'success',
                'trace_id': trace_id,
                'profile': profile_data,
                'pathway': pathway_data,
                'recommendations': recommendations,
                'explanations': xai_explanations,
                'sample_content': sample_content,
                'metrics': {
                    'total_steps': len(workflow_execution.steps),
                    'total_duration': workflow_execution.duration,
                    'steps': workflow_execution.steps
                }
            }
            
            self.logger.info(
                f"[{workflow_id}] Workflow completed in {workflow_execution.duration:.2f}s"
            )
            
            self.metrics['workflows_completed'] += 1
            
        except Exception as e:
            self.logger.error(f"[{workflow_id}] Workflow failed: {str(e)}")
            
            workflow_execution.status = WorkflowStatus.FAILED
            workflow_execution.end_time = datetime.now()
            workflow_execution.errors.append(str(e))
            
            result = {
                'workflow_id': workflow_id,
                'status': 'error',
                'error': str(e),
                'completed_steps': workflow_execution.steps,
                'errors': workflow_execution.errors
            }
            
            self.metrics['workflows_failed'] += 1
        
        finally:
            # Move to history and remove from active
            self.workflow_history.append(workflow_execution)
            self.active_workflows.pop(workflow_id, None)
            
            # Keep only last 100 workflows in history
            if len(self.workflow_history) > 100:
                self.workflow_history = self.workflow_history[-100:]
        
        return result
    
    async def execute_content_generation_workflow(
        self,
        learner_profile: Dict[str, Any],
        topic: str,
        content_type: str = 'quiz',
        workflow_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Execute content generation workflow
        
        Args:
            learner_profile: Learner profile
            topic: Topic to generate content for
            content_type: Type of content (quiz, explanation, exercise, summary)
            workflow_id: Optional workflow ID
            
        Returns:
            Generated content with metadata
        """
        workflow_id = workflow_id or f"content_{uuid.uuid4()}"
        
        workflow_execution = WorkflowExecution(
            workflow_id=workflow_id,
            workflow_type=f"content_{content_type}",
            status=WorkflowStatus.RUNNING,
            start_time=datetime.now()
        )
        
        self.active_workflows[workflow_id] = workflow_execution
        
        self.logger.info(
            f"[{workflow_id}] Starting content generation workflow for {content_type} on '{topic}'"
        )
        
        try:
            trace_id = str(uuid.uuid4())
            step_start = time.time()
            
            # Determine content generation parameters
            action_mapping = {
                'quiz': 'generate_quiz',
                'explanation': 'generate_explanation',
                'exercise': 'generate_exercise',
                'summary': 'generate_summary',
                'assessment': 'generate_assessment'
            }
            
            action = action_mapping.get(content_type, 'generate_explanation')
            
            # Prepare message
            msg = AgentMessage(
                sender="Orchestrator",
                receiver="content_generator",
                content={
                    'action': action,
                    'topic': topic,
                    'learner_profile': learner_profile,
                    'content_type': content_type,
                    'workflow_id': workflow_id,
                    'parameters': {
                        'num_questions': 5 if content_type == 'quiz' else None,
                        'depth': self._determine_content_depth(learner_profile),
                        'format': self._determine_content_format(learner_profile)
                    }
                },
                message_type="request",
                trace_id=trace_id
            )
            
            # Execute
            response = await self.route_message(msg, trace_id)
            
            workflow_execution.steps.append({
                'step': f'content_generation_{content_type}',
                'duration': time.time() - step_start,
                'status': 'completed' if response.message_type != 'error' else 'failed'
            })
            
            if response.message_type == 'error':
                raise Exception(f"Content generation failed: {response.content.get('error')}")
            
            # Workflow completed
            workflow_execution.status = WorkflowStatus.COMPLETED
            workflow_execution.end_time = datetime.now()
            workflow_execution.duration = (
                workflow_execution.end_time - workflow_execution.start_time
            ).total_seconds()
            
            result = {
                'workflow_id': workflow_id,
                'status': 'success',
                'trace_id': trace_id,
                'content_type': content_type,
                'topic': topic,
                'content': response.content,
                'metrics': {
                    'duration': workflow_execution.duration,
                    'steps': workflow_execution.steps
                }
            }
            
            self.metrics['workflows_completed'] += 1
            
        except Exception as e:
            self.logger.error(f"[{workflow_id}] Content generation failed: {str(e)}")
            
            workflow_execution.status = WorkflowStatus.FAILED
            workflow_execution.end_time = datetime.now()
            workflow_execution.errors.append(str(e))
            
            result = {
                'workflow_id': workflow_id,
                'status': 'error',
                'error': str(e),
                'content_type': content_type,
                'topic': topic
            }
            
            self.metrics['workflows_failed'] += 1
        
        finally:
            self.workflow_history.append(workflow_execution)
            self.active_workflows.pop(workflow_id, None)
        
        return result
    
    def _determine_content_depth(self, learner_profile: Dict[str, Any]) -> str:
        """Determine appropriate content depth based on learner profile"""
        skill_level = learner_profile.get('skill_level', 0.5)
        
        if skill_level < 0.3:
            return 'beginner'
        elif skill_level < 0.7:
            return 'intermediate'
        else:
            return 'advanced'
    
    def _determine_content_format(self, learner_profile: Dict[str, Any]) -> str:
        """Determine preferred content format based on learning style"""
        learning_style = learner_profile.get('learning_style', 'balanced')
        
        style_mapping = {
            'visual': 'diagram',
            'auditory': 'audio',
            'reading': 'text',
            'kinesthetic': 'interactive',
            'balanced': 'multimedia'
        }
        
        return style_mapping.get(learning_style, 'multimedia')
    
    async def execute_batch_workflow(
        self,
        batch_data: List[Dict[str, Any]],
        workflow_type: str = 'recommendation',
        max_concurrent: int = 5
    ) -> Dict[str, Any]:
        """
        Execute workflow for batch of data
        
        Args:
            batch_data: List of data items to process
            workflow_type: Type of workflow to execute
            max_concurrent: Maximum concurrent executions
            
        Returns:
            Batch results
        """
        batch_id = f"batch_{uuid.uuid4()}"
        self.logger.info(f"Starting batch workflow {batch_id} with {len(batch_data)} items")
        
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_item(item):
            async with semaphore:
                if workflow_type == 'recommendation':
                    return await self.execute_recommendation_workflow(
                        learner_data=item.get('learner_data', {}),
                        available_content=item.get('available_content', []),
                        workflow_id=f"{batch_id}_{item.get('id', 'item')}"
                    )
                elif workflow_type == 'content':
                    return await self.execute_content_generation_workflow(
                        learner_profile=item.get('learner_profile', {}),
                        topic=item.get('topic', ''),
                        content_type=item.get('content_type', 'explanation'),
                        workflow_id=f"{batch_id}_{item.get('id', 'item')}"
                    )
                else:
                    return {'error': f'Unknown workflow type: {workflow_type}'}
        
        # Process batch concurrently
        tasks = [process_item(item) for item in batch_data]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        successful = []
        failed = []
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                failed.append({
                    'index': i,
                    'error': str(result)
                })
            elif result.get('status') == 'success':
                successful.append(result)
            else:
                failed.append({
                    'index': i,
                    'error': result.get('error', 'Unknown error')
                })
        
        batch_result = {
            'batch_id': batch_id,
            'workflow_type': workflow_type,
            'total_items': len(batch_data),
            'successful': len(successful),
            'failed': len(failed),
            'success_rate': len(successful) / len(batch_data) if batch_data else 0,
            'results': {
                'successful': successful[:10],  # Limit for response size
                'failed': failed[:10]
            },
            'metrics': {
                'processing_time': time.time() - start_time if 'start_time' in locals() else 0,
                'concurrency': max_concurrent
            }
        }
        
        self.logger.info(
            f"Batch workflow {batch_id} completed: "
            f"{len(successful)} successful, {len(failed)} failed"
        )
        
        return batch_result
    
    async def health_check(self, deep: bool = False) -> Dict[str, Any]:
        """
        Check health of all agents
        
        Args:
            deep: If True, perform deep health check with test messages
            
        Returns:
            Health status
        """
        self.logger.info("Performing health check" + (" (deep)" if deep else ""))
        
        health = {
            'orchestrator': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'agents': {},
            'workflows': {
                'active': len(self.active_workflows),
                'completed': len([w for w in self.workflow_history if w.status == WorkflowStatus.COMPLETED]),
                'failed': len([w for w in self.workflow_history if w.status == WorkflowStatus.FAILED])
            },
            'metrics': self.metrics.copy()
        }
        
        for agent_name, metadata in self.agents.items():
            agent_health = {
                'name': metadata.agent.name,
                'role': metadata.agent.role,
                'status': metadata.status.value,
                'circuit_breaker': self.circuit_breakers[agent_name].state,
                'metrics': {
                    'call_count': metadata.call_count,
                    'error_count': metadata.error_count,
                    'error_rate': metadata.error_count / metadata.call_count if metadata.call_count > 0 else 0,
                    'avg_response_time': metadata.response_time_avg
                },
                'dependencies': list(metadata.dependencies),
                'tags': list(metadata.tags)
            }
            
            # Deep health check
            if deep and metadata.status != AgentStatus.UNHEALTHY:
                try:
                    test_msg = AgentMessage(
                        sender="Orchestrator",
                        receiver=agent_name,
                        content={'action': 'health_check'},
                        message_type="request"
                    )
                    
                    async with asyncio.timeout(5.0):
                        response = await metadata.agent.act(test_msg)
                    
                    agent_health['deep_check'] = 'passed'
                    agent_health['response_time'] = metadata.response_time_avg
                    
                    if response.message_type == 'error':
                        agent_health['deep_check'] = 'failed'
                        metadata.status = AgentStatus.DEGRADED
                    
                except Exception as e:
                    agent_health['deep_check'] = 'failed'
                    agent_health['error'] = str(e)
                    metadata.status = AgentStatus.DEGRADED
            
            health['agents'][agent_name] = agent_health
        
        # Overall health status
        unhealthy_agents = [
            name for name, data in health['agents'].items()
            if data['status'] in ['unhealthy', 'degraded']
        ]
        
        if unhealthy_agents:
            health['orchestrator'] = 'degraded'
            health['unhealthy_agents'] = unhealthy_agents
        
        self.logger.info(f"Health check completed: {health['orchestrator']}")
        return health
    
    def _update_metrics(self):
        """Update orchestrator metrics"""
        # Calculate average response time across all agents
        total_calls = sum(m.call_count for m in self.agents.values())
        total_time = sum(m.response_time_avg * m.call_count for m in self.agents.values())
        
        if total_calls > 0:
            self.metrics['avg_response_time'] = total_time / total_calls
        
        # Calculate success rate
        self.metrics['success_rate'] = (
            (self.metrics['total_messages'] - self.metrics['failed_messages']) / 
            self.metrics['total_messages'] if self.metrics['total_messages'] > 0 else 1.0
        )
    
    def get_workflow_status(self, workflow_id: str) -> Optional[Dict[str, Any]]:
        """Get status of specific workflow"""
        if workflow_id in self.active_workflows:
            workflow = self.active_workflows[workflow_id]
            return {
                'workflow_id': workflow.workflow_id,
                'type': workflow.workflow_type,
                'status': workflow.status.value,
                'start_time': workflow.start_time.isoformat(),
                'duration': (
                    (datetime.now() - workflow.start_time).total_seconds()
                    if workflow.end_time is None else workflow.duration
                ),
                'steps_completed': len(workflow.steps),
                'steps': workflow.steps,
                'errors': workflow.errors
            }
        
        # Check history
        for workflow in self.workflow_history:
            if workflow.workflow_id == workflow_id:
                return {
                    'workflow_id': workflow.workflow_id,
                    'type': workflow.workflow_type,
                    'status': workflow.status.value,
                    'start_time': workflow.start_time.isoformat(),
                    'end_time': workflow.end_time.isoformat() if workflow.end_time else None,
                    'duration': workflow.duration,
                    'steps_completed': len(workflow.steps),
                    'steps': workflow.steps,
                    'errors': workflow.errors,
                    'metrics': workflow.metrics
                }
        
        return None
    
    def get_system_metrics(self) -> Dict[str, Any]:
        """Get comprehensive system metrics"""
        agent_metrics = {}
        for name, metadata in self.agents.items():
            agent_metrics[name] = {
                'status': metadata.status.value,
                'call_count': metadata.call_count,
                'error_count': metadata.error_count,
                'error_rate': metadata.error_count / metadata.call_count if metadata.call_count > 0 else 0,
                'avg_response_time': metadata.response_time_avg,
                'circuit_breaker': self.circuit_breakers[name].state
            }
        
        workflow_metrics = {
            'active': len(self.active_workflows),
            'completed_24h': len([
                w for w in self.workflow_history
                if w.status == WorkflowStatus.COMPLETED and
                (datetime.now() - w.end_time).total_seconds() < 86400
            ]),
            'failed_24h': len([
                w for w in self.workflow_history
                if w.status == WorkflowStatus.FAILED and
                (datetime.now() - w.end_time).total_seconds() < 86400
            ]),
            'avg_duration': (
                sum(w.duration for w in self.workflow_history if w.duration is not None) /
                len([w for w in self.workflow_history if w.duration is not None])
                if any(w.duration is not None for w in self.workflow_history) else 0
            )
        }
        
        return {
            'timestamp': datetime.now().isoformat(),
            'agents': agent_metrics,
            'workflows': workflow_metrics,
            'orchestrator': self.metrics,
            'memory_usage': self._get_memory_usage()
        }
    
    def _get_memory_usage(self) -> Dict[str, float]:
        """Get memory usage information"""
        try:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            
            return {
                'rss_mb': memory_info.rss / 1024 / 1024,
                'vms_mb': memory_info.vms / 1024 / 1024,
                'percent': process.memory_percent()
            }
        except ImportError:
            return {'error': 'psutil not available'}
    
    def _setup_shutdown_handler(self):
        """Setup graceful shutdown handler"""
        import signal
        
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum}, initiating graceful shutdown...")
            asyncio.create_task(self.shutdown())
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    async def shutdown(self, timeout: float = 30.0):
        """
        Graceful shutdown
        
        Args:
            timeout: Maximum time to wait for cleanup
        """
        self.logger.info("Initiating graceful shutdown...")
        
        # 1. Stop accepting new workflows
        self.logger.info("Stopping new workflow acceptance...")
        
        # 2. Wait for active workflows to complete
        if self.active_workflows:
            self.logger.info(f"Waiting for {len(self.active_workflows)} active workflows to complete...")
            
            start_time = time.time()
            while self.active_workflows and time.time() - start_time < timeout:
                await asyncio.sleep(1)
            
            if self.active_workflows:
                self.logger.warning(f"{len(self.active_workflows)} workflows did not complete in time")
        
        # 3. Perform agent cleanup if they have shutdown method
        self.logger.info("Cleaning up agents...")
        for agent_name, metadata in self.agents.items():
            try:
                if hasattr(metadata.agent, 'shutdown'):
                    await metadata.agent.shutdown()
                    self.logger.info(f"Agent {agent_name} shutdown completed")
            except Exception as e:
                self.logger.error(f"Error shutting down agent {agent_name}: {e}")
        
        # 4. Save metrics and state
        self.logger.info("Saving system state...")
        self._save_system_state()
        
        self.logger.info("Shutdown completed")
    
    def _save_system_state(self):
        """Save system state for restart"""
        try:
            state = {
                'metrics': self.metrics,
                'agent_stats': {
                    name: {
                        'call_count': metadata.call_count,
                        'error_count': metadata.error_count,
                        'status': metadata.status.value
                    }
                    for name, metadata in self.agents.items()
                },
                'timestamp': datetime.now().isoformat()
            }
            
            # In production, save to file or database
            self.logger.info(f"System state saved: {json.dumps(state, indent=2)}")
        except Exception as e:
            self.logger.error(f"Error saving system state: {e}")


# =============================================================================
# DECORATORS FOR EASY INTEGRATION
# =============================================================================

def orchestrator_workflow(workflow_type: str):
    """
    Decorator to register functions as orchestrator workflows
    
    Usage:
    @orchestrator_workflow('custom')
    async def custom_workflow(orchestrator, data):
        # Your workflow logic
        return result
    """
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(orchestrator, *args, **kwargs):
            workflow_id = f"{workflow_type}_{uuid.uuid4()}"
            
            workflow_execution = WorkflowExecution(
                workflow_id=workflow_id,
                workflow_type=workflow_type,
                status=WorkflowStatus.RUNNING,
                start_time=datetime.now()
            )
            
            orchestrator.active_workflows[workflow_id] = workflow_execution
            
            try:
                result = await func(orchestrator, *args, **kwargs)
                
                workflow_execution.status = WorkflowStatus.COMPLETED
                workflow_execution.end_time = datetime.now()
                workflow_execution.duration = (
                    workflow_execution.end_time - workflow_execution.start_time
                ).total_seconds()
                
                return result
                
            except Exception as e:
                workflow_execution.status = WorkflowStatus.FAILED
                workflow_execution.end_time = datetime.now()
                workflow_execution.errors.append(str(e))
                raise
                
            finally:
                orchestrator.workflow_history.append(workflow_execution)
                orchestrator.active_workflows.pop(workflow_id, None)
        
        return wrapper
    return decorator


# =============================================================================
# QUICK START UTILITY FUNCTIONS
# =============================================================================

async def create_orchestrator(
    max_retries: int = 3,
    retry_delay: float = 0.1,
    timeout_seconds: float = 30.0,
    enable_tracing: bool = True
) -> Orchestrator:
    """
    Create and initialize orchestrator
    
    Args:
        max_retries: Maximum retry attempts
        retry_delay: Initial retry delay in seconds
        timeout_seconds: Timeout for agent responses
        enable_tracing: Enable distributed tracing
        
    Returns:
        Initialized Orchestrator instance
    """
    orchestrator = Orchestrator(
        max_retries=max_retries,
        retry_delay=retry_delay,
        timeout_seconds=timeout_seconds,
        enable_tracing=enable_tracing
    )
    
    # Perform initial health check
    health = await orchestrator.health_check(deep=True)
    logger = setup_logger("Orchestrator")
    
    if health['orchestrator'] == 'healthy':
        logger.info("Orchestrator initialized successfully")
    else:
        logger.warning(f"Orchestrator initialized with issues: {health.get('unhealthy_agents', [])}")
    
    return orchestrator


# Example usage
if __name__ == "__main__":
    async def main():
        # Create orchestrator
        orchestrator = await create_orchestrator()
        
        # Check health
        health = await orchestrator.health_check()
        print("Health check:", json.dumps(health, indent=2))
        
        # List agents
        agents = orchestrator.list_agents()
        print("Registered agents:", json.dumps(agents, indent=2))
        
        # Execute sample workflow
        sample_data = {
            'learner_id': 'test_learner_001',
            'learning_goal': 'Learn Python',
            'skill_level': 0.6,
            'learning_style': 'visual'
        }
        
        sample_content = [
            {'id': 'python_basics', 'title': 'Python Basics', 'difficulty': 0.3},
            {'id': 'python_advanced', 'title': 'Python Advanced', 'difficulty': 0.7}
        ]
        
        result = await orchestrator.execute_recommendation_workflow(
            learner_data=sample_data,
            available_content=sample_content
        )
        
        print("Workflow result:", json.dumps(result, indent=2))
        
        # Get metrics
        metrics = orchestrator.get_system_metrics()
        print("System metrics:", json.dumps(metrics, indent=2))
        
        # Graceful shutdown
        await orchestrator.shutdown()
    
    asyncio.run(main())