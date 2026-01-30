"""
Base agent class for all agents in the system
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field
from utils.logger import setup_logger
import uuid


class MessageType(str, Enum):
    """Types de messages standardisés"""
    REQUEST = "request"
    RESPONSE = "response"
    BROADCAST = "broadcast"
    ACKNOWLEDGMENT = "acknowledgment"
    ERROR = "error"


class AgentMessage(BaseModel):
    """Standard message format for agent communication"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    sender: str
    receiver: str
    content: Dict[str, Any]
    message_type: MessageType
    timestamp: datetime = Field(default_factory=datetime.now)
    priority: int = 1  # 1=low, 5=high
    requires_response: bool = False
    
    class Config:
        arbitrary_types_allowed = True


class AgentStatus(str, Enum):
    """Status des agents"""
    IDLE = "idle"
    PROCESSING = "processing"
    ERROR = "error"
    BUSY = "busy"


class BaseAgent(ABC):
    """Base class for all agents in the multi-agent system"""
    
    def __init__(self, name: str, role: str, capabilities: List[str] = None):
        self.name = name
        self.role = role
        self.capabilities = capabilities or []
        self.status = AgentStatus.IDLE
        self.logger = setup_logger(f"Agent-{name}")
        self.memory = {}  # Local memory for agent
        self.message_history = []  # Message history
        self.message_handlers = {}  # Registered message handlers
        self.performance_metrics = {
            "messages_processed": 0,
            "processing_time_total": 0.0,
            "last_processed": None
        }
        
        # Register default message handlers
        self.register_handler(MessageType.REQUEST, self._handle_request)
        self.register_handler(MessageType.RESPONSE, self._handle_response)
    
    @abstractmethod
    async def act(self, message: AgentMessage) -> AgentMessage:
        """
        Main action method - to be implemented by subclasses
        
        Args:
            message: Incoming message
            
        Returns:
            Response message
        """
        pass
    
    async def process_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Process incoming message with timing and error handling
        
        Args:
            message: Incoming message
            
        Returns:
            Response message or None
        """
        import time
        start_time = time.time()
        
        try:
            self.status = AgentStatus.PROCESSING
            self.add_message_to_history(message)
            
            # Log reception
            self.logger.info(f"📨 Received message from {message.sender} | Type: {message.message_type}")
            
            # Process based on message type
            response = await self._route_message(message)
            
            # Update metrics
            processing_time = time.time() - start_time
            self.performance_metrics["messages_processed"] += 1
            self.performance_metrics["processing_time_total"] += processing_time
            self.performance_metrics["last_processed"] = datetime.now()
            
            self.logger.info(f"✅ Processed message in {processing_time:.3f}s")
            
            if response:
                self.add_message_to_history(response)
            
            self.status = AgentStatus.IDLE
            return response
            
        except Exception as e:
            self.status = AgentStatus.ERROR
            self.logger.error(f"❌ Error processing message: {e}")
            
            # Create error response
            error_response = AgentMessage(
                sender=self.name,
                receiver=message.sender,
                content={"error": str(e), "original_message": message.id},
                message_type=MessageType.ERROR,
                priority=5
            )
            return error_response
    
    async def _route_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Route message to appropriate handler"""
        handler = self.message_handlers.get(message.message_type)
        if handler:
            return await handler(message)
        else:
            # Default to act() method
            return await self.act(message)
    
    def register_handler(self, message_type: MessageType, handler: Callable):
        """Register a handler for specific message type"""
        self.message_handlers[message_type] = handler
        self.logger.info(f"Registered handler for {message_type}")
    
    async def _handle_request(self, message: AgentMessage) -> AgentMessage:
        """Default request handler"""
        self.logger.info(f"Handling request: {message.content}")
        response_content = await self.process_request(message.content)
        
        return AgentMessage(
            sender=self.name,
            receiver=message.sender,
            content=response_content,
            message_type=MessageType.RESPONSE,
            requires_response=False
        )
    
    async def _handle_response(self, message: AgentMessage) -> AgentMessage:
        """Default response handler"""
        self.logger.info(f"Received response from {message.sender}")
        return message  # Just pass through for now
    
    async def process_request(self, content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process request content - to be overridden by subclasses
        
        Args:
            content: Request content
            
        Returns:
            Processed content
        """
        # Default implementation - override in subclasses
        return {"status": "processed", "agent": self.name}
    
    def save_to_memory(self, key: str, value: Any, metadata: Dict = None):
        """Save data to agent memory with metadata"""
        self.memory[key] = {
            "value": value,
            "timestamp": datetime.now(),
            "metadata": metadata or {}
        }
        self.logger.debug(f"💾 Saved to memory: {key}")
    
    def get_from_memory(self, key: str) -> Optional[Any]:
        """Retrieve data from agent memory"""
        entry = self.memory.get(key)
        return entry["value"] if entry else None
    
    def add_message_to_history(self, message: AgentMessage):
        """Log message to history"""
        self.message_history.append({
            "message": message,
            "timestamp": datetime.now(),
            "agent_status": self.status
        })
    
    def get_recent_messages(self, count: int = 5) -> List[Dict]:
        """Get recent messages with context"""
        return self.message_history[-count:]
    
    def clear_memory(self, pattern: str = None):
        """Clear agent memory (optionally by pattern)"""
        if pattern:
            keys_to_delete = [k for k in self.memory.keys() if pattern in k]
            for key in keys_to_delete:
                del self.memory[key]
            self.logger.info(f"Cleared {len(keys_to_delete)} memory entries matching '{pattern}'")
        else:
            self.memory.clear()
            self.logger.info("Cleared all memory")
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get agent performance metrics"""
        avg_time = 0
        if self.performance_metrics["messages_processed"] > 0:
            avg_time = (self.performance_metrics["processing_time_total"] / 
                       self.performance_metrics["messages_processed"])
        
        return {
            "agent_name": self.name,
            "role": self.role,
            "status": self.status,
            "messages_processed": self.performance_metrics["messages_processed"],
            "avg_processing_time": avg_time,
            "memory_usage": len(self.memory),
            "message_history_size": len(self.message_history),
            "capabilities": self.capabilities,
            "last_processed": self.performance_metrics["last_processed"]
        }
    
    def log_action(self, action: str, details: Dict[str, Any], level: str = "info"):
        """Log agent action with different levels"""
        log_method = getattr(self.logger, level, self.logger.info)
        log_method(f"🔧 {self.name}: {action} | Details: {details}")
    
    def can_handle(self, capability: str) -> bool:
        """Check if agent has specific capability"""
        return capability in self.capabilities
    
    def __str__(self):
        return f"Agent(name='{self.name}', role='{self.role}', status='{self.status}')"
    
    def __repr__(self):
        return f"BaseAgent(name='{self.name}', role='{self.role}')"