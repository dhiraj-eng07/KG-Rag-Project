"""
Logger: Logging configuration and utilities
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any
import json
import yaml

def setup_logger(
    name: str = "kg_rag",
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None,
    config_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logger with configuration
    
    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        log_format: Optional custom log format
        config_file: Optional config file path
        
    Returns:
        Configured logger
    """
    # Load config if provided
    if config_file:
        config = _load_logging_config(config_file)
        if config:
            return _setup_logger_from_config(name, config)
    
    # Default configuration
    logger = logging.getLogger(name)
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Set level
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    # Create formatter
    if not log_format:
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger

def _load_logging_config(config_file: str) -> Optional[Dict[str, Any]]:
    """Load logging configuration from file"""
    config_path = Path(config_file)
    
    if not config_path.exists():
        return None
    
    try:
        if config_path.suffix in ['.yaml', '.yml']:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        elif config_path.suffix == '.json':
            with open(config_path, 'r') as f:
                return json.load(f)
        else:
            # Assume it's a Python config file
            import importlib.util
            spec = importlib.util.spec_from_file_location("logging_config", config_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.LOGGING_CONFIG
    except Exception as e:
        print(f"Failed to load logging config: {e}")
        return None

def _setup_logger_from_config(name: str, config: Dict[str, Any]) -> logging.Logger:
    """Set up logger from configuration dictionary"""
    import logging.config
    
    try:
        logging.config.dictConfig(config)
        return logging.getLogger(name)
    except Exception as e:
        print(f"Failed to configure logger from config: {e}")
        return setup_logger(name)  # Fall back to default

class StructuredLogger:
    """
    Structured logger for JSON logging
    """
    
    def __init__(self, name: str = "kg_rag_structured", **kwargs):
        self.logger = logging.getLogger(name)
        self.extra_fields = kwargs
    
    def debug(self, message: str, **kwargs):
        """Log debug message with structured data"""
        self._log(logging.DEBUG, message, kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message with structured data"""
        self._log(logging.INFO, message, kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with structured data"""
        self._log(logging.WARNING, message, kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with structured data"""
        self._log(logging.ERROR, message, kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message with structured data"""
        self._log(logging.CRITICAL, message, kwargs)
    
    def _log(self, level: int, message: str, data: Dict[str, Any]):
        """Internal logging method"""
        log_data = {**self.extra_fields, **data}
        
        if self.logger.isEnabledFor(level):
            # Format as JSON
            import json
            log_record = {
                "timestamp": logging.Formatter().formatTime(
                    logging.LogRecord(
                        name=self.logger.name,
                        level=level,
                        pathname="",
                        lineno=0,
                        msg="",
                        args=(),
                        exc_info=None
                    )
                ),
                "level": logging.getLevelName(level),
                "message": message,
                "data": log_data
            }
            
            self.logger.log(level, json.dumps(log_record))

def get_logger(name: str = "kg_rag") -> logging.Logger:
    """
    Get or create logger with default configuration
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If logger already has handlers, return it
    if logger.handlers:
        return logger
    
    # Otherwise, set up default configuration
    return setup_logger(name)