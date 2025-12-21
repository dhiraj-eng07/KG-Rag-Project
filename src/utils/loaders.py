"""
Loaders: Configuration and data loading utilities
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
import csv
import pickle
import logging

logger = logging.getLogger(__name__)


class ConfigLoader:
    """
    Configuration loader for YAML and JSON files
    """
    
    @staticmethod
    def load_yaml(filepath: Union[str, Path]) -> Dict[str, Any]:
        """
        Load YAML configuration file
        
        Args:
            filepath: Path to YAML file
            
        Returns:
            Configuration dictionary
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.debug(f"Loaded YAML config from {filepath}")
        return config or {}
    
    @staticmethod
    def load_json(filepath: Union[str, Path]) -> Dict[str, Any]:
        """
        Load JSON configuration file
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            Configuration dictionary
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            config = json.load(f)
        
        logger.debug(f"Loaded JSON config from {filepath}")
        return config
    
    @staticmethod
    def load_config(filepath: Union[str, Path]) -> Dict[str, Any]:
        """
        Load configuration file (auto-detect format)
        
        Args:
            filepath: Path to config file
            
        Returns:
            Configuration dictionary
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        
        if filepath.suffix in ['.yaml', '.yml']:
            return ConfigLoader.load_yaml(filepath)
        elif filepath.suffix == '.json':
            return ConfigLoader.load_json(filepath)
        else:
            raise ValueError(f"Unsupported config format: {filepath.suffix}")
    
    @staticmethod
    def save_yaml(config: Dict[str, Any], filepath: Union[str, Path]) -> None:
        """
        Save configuration to YAML file
        
        Args:
            config: Configuration dictionary
            filepath: Path to save YAML file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        logger.debug(f"Saved YAML config to {filepath}")
    
    @staticmethod
    def save_json(config: Dict[str, Any], filepath: Union[str, Path]) -> None:
        """
        Save configuration to JSON file
        
        Args:
            config: Configuration dictionary
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.debug(f"Saved JSON config to {filepath}")


class DataLoader:
    """
    Data loading utilities for various formats
    """
    
    @staticmethod
    def load_csv(filepath: Union[str, Path], 
                delimiter: str = ',',
                encoding: str = 'utf-8') -> List[Dict[str, Any]]:
        """
        Load CSV file
        
        Args:
            filepath: Path to CSV file
            delimiter: Column delimiter
            encoding: File encoding
            
        Returns:
            List of dictionaries (one per row)
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"CSV file not found: {filepath}")
        
        data = []
        
        with open(filepath, 'r', encoding=encoding) as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            
            for row in reader:
                # Convert empty strings to None
                processed_row = {}
                for key, value in row.items():
                    if value == '':
                        processed_row[key] = None
                    else:
                        # Try to parse numbers
                        try:
                            if '.' in value:
                                processed_row[key] = float(value)
                            else:
                                processed_row[key] = int(value)
                        except (ValueError, TypeError):
                            processed_row[key] = value
                
                data.append(processed_row)
        
        logger.debug(f"Loaded {len(data)} rows from CSV: {filepath}")
        return data
    
    @staticmethod
    def save_csv(data: List[Dict[str, Any]], 
                filepath: Union[str, Path],
                fieldnames: Optional[List[str]] = None,
                delimiter: str = ',',
                encoding: str = 'utf-8') -> None:
        """
        Save data to CSV file
        
        Args:
            data: List of dictionaries
            filepath: Path to save CSV file
            fieldnames: Optional list of field names
            delimiter: Column delimiter
            encoding: File encoding
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if not data:
            logger.warning("No data to save to CSV")
            return
        
        if fieldnames is None:
            # Get fieldnames from first row
            fieldnames = list(data[0].keys())
        
        with open(filepath, 'w', encoding=encoding, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(data)
        
        logger.debug(f"Saved {len(data)} rows to CSV: {filepath}")
    
    @staticmethod
    def load_text(filepath: Union[str, Path],
                 encoding: str = 'utf-8') -> str:
        """
        Load text file
        
        Args:
            filepath: Path to text file
            encoding: File encoding
            
        Returns:
            File contents as string
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Text file not found: {filepath}")
        
        with open(filepath, 'r', encoding=encoding) as f:
            text = f.read()
        
        logger.debug(f"Loaded text file: {filepath} ({len(text)} chars)")
        return text
    
    @staticmethod
    def save_text(text: str, 
                 filepath: Union[str, Path],
                 encoding: str = 'utf-8') -> None:
        """
        Save text to file
        
        Args:
            text: Text content
            filepath: Path to save text file
            encoding: File encoding
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding=encoding) as f:
            f.write(text)
        
        logger.debug(f"Saved text file: {filepath} ({len(text)} chars)")
    
    @staticmethod
    def load_pickle(filepath: Union[str, Path]) -> Any:
        """
        Load pickle file
        
        Args:
            filepath: Path to pickle file
            
        Returns:
            Unpickled data
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Pickle file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        logger.debug(f"Loaded pickle file: {filepath}")
        return data
    
    @staticmethod
    def save_pickle(data: Any, filepath: Union[str, Path]) -> None:
        """
        Save data to pickle file
        
        Args:
            data: Data to pickle
            filepath: Path to save pickle file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        logger.debug(f"Saved pickle file: {filepath}")
    
    @staticmethod
    def load_jsonl(filepath: Union[str, Path],
                  encoding: str = 'utf-8') -> List[Dict[str, Any]]:
        """
        Load JSONL file (JSON Lines)
        
        Args:
            filepath: Path to JSONL file
            encoding: File encoding
            
        Returns:
            List of dictionaries
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"JSONL file not found: {filepath}")
        
        data = []
        
        with open(filepath, 'r', encoding=encoding) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:  # Skip empty lines
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Error parsing JSONL line {line_num}: {e}")
        
        logger.debug(f"Loaded {len(data)} objects from JSONL: {filepath}")
        return data
    
    @staticmethod
    def save_jsonl(data: List[Dict[str, Any]],
                  filepath: Union[str, Path],
                  encoding: str = 'utf-8') -> None:
        """
        Save data to JSONL file
        
        Args:
            data: List of dictionaries
            filepath: Path to save JSONL file
            encoding: File encoding
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding=encoding) as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
        
        logger.debug(f"Saved {len(data)} objects to JSONL: {filepath}")