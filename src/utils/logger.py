"""
Logging utilities
"""

from loguru import logger
import sys
from pathlib import Path


def setup_logger(config: dict = None):
    """
    Setup logger with configuration
    
    Args:
        config: Configuration dictionary
    """
    # Remove default handler
    logger.remove()
    
    # Console handler
    logger.add(
        sys.stdout,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        level="INFO"
    )
    
    # File handler
    if config and 'logging' in config:
        log_file = config['logging'].get('file', 'logs/app.log')
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.add(
            log_file,
            format=config['logging'].get('format', "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"),
            level=config['logging'].get('level', 'INFO'),
            rotation=config['logging'].get('rotation', '10 MB')
        )
    
    return logger
