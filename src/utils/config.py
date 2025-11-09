"""
Utility functions for configuration management
"""

import yaml
from pathlib import Path
from typing import Dict, Any


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def get_data_paths(config: Dict[str, Any]) -> Dict[str, Path]:
    """
    Get all data paths from config
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Dictionary of Path objects
    """
    base_dir = Path(__file__).parent.parent.parent
    
    paths = {
        'raw_dir': base_dir / config['data']['raw_dir'],
        'processed_dir': base_dir / config['data']['processed_dir'],
        'models_dir': base_dir / config['data']['models_dir'],
    }
    
    # Create directories if they don't exist
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    
    return paths


def get_file_path(config: Dict[str, Any], data_type: str, file_key: str) -> Path:
    """
    Get specific file path
    
    Args:
        config: Configuration dictionary
        data_type: 'raw', 'processed', or 'models'
        file_key: Key in config for filename
        
    Returns:
        Path object
    """
    base_dir = Path(__file__).parent.parent.parent
    dir_path = base_dir / config['data'][f'{data_type}_dir']
    dir_path.mkdir(parents=True, exist_ok=True)
    
    return dir_path / config['data'][file_key]
