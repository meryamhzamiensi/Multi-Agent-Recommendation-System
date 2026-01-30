"""
Logging utility module
"""
import logging
from pythonjsonlogger import jsonlogger
import sys


def setup_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    """Setup a logger with JSON formatting"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level))
    
    # JSON handler for structured logging
    json_handler = logging.StreamHandler(sys.stdout)
    json_handler.setFormatter(jsonlogger.JsonFormatter())
    
    # Console handler for readable output
    console_handler = logging.StreamHandler(sys.stdout)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_formatter)
    
    logger.addHandler(console_handler)
    
    return logger
