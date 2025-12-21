"""
Validators: Data and schema validation utilities
"""

from typing import Dict, List, Any, Optional, Union, Set, Tuple
import re
import json
from datetime import datetime
from pydantic import BaseModel, ValidationError
import logging

logger = logging.getLogger(__name__)


class SchemaValidator:
    """
    Schema validation utilities
    """
    
    @staticmethod
    def validate_json_schema(data: Dict[str, Any], 
                           schema: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate data against JSON schema (simplified)
        
        Args:
            data: Data to validate
            schema: JSON schema
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []
        
        # Check required fields
        required_fields = schema.get("required", [])
        for field in required_fields:
            if field not in data:
                errors.append(f"Missing required field: {field}")
        
        # Check field types
        properties = schema.get("properties", {})
        for field, value in data.items():
            if field in properties:
                field_schema = properties[field]
                field_type = field_schema.get("type")
                
                if field_type:
                    type_ok = SchemaValidator._check_type(value, field_type)
                    if not type_ok:
                        errors.append(f"Field '{field}' has wrong type. Expected {field_type}, got {type(value).__name__}")
                
                # Check enum if specified
                enum_values = field_schema.get("enum")
                if enum_values and value not in enum_values:
                    errors.append(f"Field '{field}' value '{value}' not in allowed values: {enum_values}")
                
                # Check pattern if specified
                pattern = field_schema.get("pattern")
                if pattern and isinstance(value, str):
                    if not re.match(pattern, value):
                        errors.append(f"Field '{field}' value '{value}' doesn't match pattern: {pattern}")
                
                # Check minimum/maximum for numbers
                if isinstance(value, (int, float)):
                    minimum = field_schema.get("minimum")
                    if minimum is not None and value < minimum:
                        errors.append(f"Field '{field}' value {value} is less than minimum {minimum}")
                    
                    maximum = field_schema.get("maximum")
                    if maximum is not None and value > maximum:
                        errors.append(f"Field '{field}' value {value} is greater than maximum {maximum}")
        
        return len(errors) == 0, errors
    
    @staticmethod
    def _check_type(value: Any, expected_type: str) -> bool:
        """Check if value matches expected type"""
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict,
            "null": type(None)
        }
        
        if expected_type not in type_map:
            return True  # Unknown type, skip validation
        
        expected = type_map[expected_type]
        
        if isinstance(expected, tuple):
            return isinstance(value, expected)
        else:
            return isinstance(value, expected)
    
    @staticmethod
    def validate_pydantic_model(data: Dict[str, Any], 
                              model_class: BaseModel) -> Tuple[bool, Optional[BaseModel], List[str]]:
        """
        Validate data using Pydantic model
        
        Args:
            data: Data to validate
            model_class: Pydantic model class
            
        Returns:
            Tuple of (is_valid, validated_model, error_messages)
        """
        try:
            model = model_class(**data)
            return True, model, []
        except ValidationError as e:
            errors = []
            for error in e.errors():
                field = " -> ".join(str(loc) for loc in error["loc"])
                msg = error["msg"]
                errors.append(f"{field}: {msg}")
            return False, None, errors
    
    @staticmethod
    def validate_graph_schema(nodes: List[Dict[str, Any]], 
                            edges: List[Dict[str, Any]],
                            schema: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate graph data against schema
        
        Args:
            nodes: List of node dictionaries
            edges: List of edge dictionaries
            schema: Graph schema
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []
        
        # Check allowed node labels
        allowed_node_labels = set(schema.get("allowed_node_labels", []))
        if allowed_node_labels:
            for node in nodes:
                label = node.get("label")
                if label and label not in allowed_node_labels:
                    errors.append(f"Node {node.get('id')} has disallowed label: {label}")
        
        # Check allowed edge labels
        allowed_edge_labels = set(schema.get("allowed_edge_labels", []))
        if allowed_edge_labels:
            for edge in edges:
                label = edge.get("label")
                if label and label not in allowed_edge_labels:
                    errors.append(f"Edge {edge.get('id')} has disallowed label: {label}")
        
        # Check edge constraints
        edge_constraints = schema.get("edge_label_constraints", [])
        if edge_constraints:
            # Build node label lookup
            node_labels = {}
            for node in nodes:
                node_labels[node["id"]] = node.get("label")
            
            for edge in edges:
                edge_label = edge.get("label")
                source_label = node_labels.get(edge.get("source"))
                target_label = node_labels.get(edge.get("target"))
                
                for constraint in edge_constraints:
                    if constraint.get("label") == edge_label:
                        if (constraint.get("from_label") != source_label or 
                            constraint.get("to_label") != target_label):
                            errors.append(
                                f"Edge {edge.get('id')} violates constraint: "
                                f"{edge_label} requires from:{constraint['from_label']}→to:{constraint['to_label']}, "
                                f"got from:{source_label}→to:{target_label}"
                            )
        
        # Check required properties
        required_props = schema.get("required_props", {})
        if required_props:
            for node in nodes:
                label = node.get("label")
                required = required_props.get(label, [])
                
                for prop in required:
                    if prop not in node.get("properties", {}):
                        errors.append(f"Node {node.get('id')} ({label}) missing required property: {prop}")
        
        return len(errors) == 0, errors


class DataValidator:
    """
    Data quality validation utilities
    """
    
    @staticmethod
    def check_completeness(data: List[Dict[str, Any]], 
                          required_fields: List[str]) -> Dict[str, Any]:
        """
        Check data completeness
        
        Args:
            data: List of data records
            required_fields: List of required field names
            
        Returns:
            Completeness statistics
        """
        if not data:
            return {
                "total_records": 0,
                "complete_records": 0,
                "completeness_rate": 0.0,
                "missing_by_field": {field: 0 for field in required_fields}
            }
        
        complete_count = 0
        missing_by_field = {field: 0 for field in required_fields}
        
        for record in data:
            is_complete = True
            
            for field in required_fields:
                value = record.get(field)
                if value is None or (isinstance(value, str) and value.strip() == ""):
                    missing_by_field[field] += 1
                    is_complete = False
            
            if is_complete:
                complete_count += 1
        
        total_records = len(data)
        completeness_rate = complete_count / total_records if total_records > 0 else 0.0
        
        return {
            "total_records": total_records,
            "complete_records": complete_count,
            "completeness_rate": completeness_rate,
            "missing_by_field": missing_by_field
        }
    
    @staticmethod
    def check_consistency(data: List[Dict[str, Any]], 
                         key_fields: List[str]) -> Dict[str, Any]:
        """
        Check data consistency (unique keys, etc.)
        
        Args:
            data: List of data records
            key_fields: List of fields that should be unique together
            
        Returns:
            Consistency statistics
        """
        if not data:
            return {
                "total_records": 0,
                "unique_keys": 0,
                "duplicates": [],
                "consistency_rate": 1.0
            }
        
        seen_keys = set()
        duplicates = []
        
        for i, record in enumerate(data):
            key_tuple = tuple(record.get(field) for field in key_fields)
            
            if key_tuple in seen_keys:
                duplicates.append({
                    "record_index": i,
                    "key_values": dict(zip(key_fields, key_tuple))
                })
            else:
                seen_keys.add(key_tuple)
        
        total_records = len(data)
        unique_keys = len(seen_keys)
        consistency_rate = unique_keys / total_records if total_records > 0 else 1.0
        
        return {
            "total_records": total_records,
            "unique_keys": unique_keys,
            "duplicates": duplicates,
            "consistency_rate": consistency_rate
        }
    
    @staticmethod
    def check_data_types(data: List[Dict[str, Any]],
                        type_spec: Dict[str, str]) -> Dict[str, Any]:
        """
        Check data types against specification
        
        Args:
            data: List of data records
            type_spec: Dictionary mapping field names to expected types
                      ('string', 'integer', 'number', 'boolean', 'date')
        
        Returns:
            Type validation statistics
        """
        if not data:
            return {
                "total_records": 0,
                "type_errors": [],
                "type_accuracy": 1.0
            }
        
        type_errors = []
        
        for i, record in enumerate(data):
            for field, expected_type in type_spec.items():
                value = record.get(field)
                
                if value is None:
                    continue  # Skip missing values
                
                type_ok = False
                
                if expected_type == "string":
                    type_ok = isinstance(value, str)
                elif expected_type == "integer":
                    type_ok = isinstance(value, int) and not isinstance(value, bool)
                elif expected_type == "number":
                    type_ok = isinstance(value, (int, float)) and not isinstance(value, bool)
                elif expected_type == "boolean":
                    type_ok = isinstance(value, bool)
                elif expected_type == "date":
                    # Try to parse as date
                    try:
                        if isinstance(value, str):
                            # Try common date formats
                            for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%Y%m%d"]:
                                try:
                                    datetime.strptime(value, fmt)
                                    type_ok = True
                                    break
                                except ValueError:
                                    continue
                        elif isinstance(value, (datetime,)):
                            type_ok = True
                    except:
                        type_ok = False
                
                if not type_ok:
                    type_errors.append({
                        "record_index": i,
                        "field": field,
                        "value": value,
                        "expected_type": expected_type,
                        "actual_type": type(value).__name__
                    })
        
        total_checks = len(data) * len(type_spec)
        type_accuracy = 1.0 - (len(type_errors) / total_checks) if total_checks > 0 else 1.0
        
        return {
            "total_records": len(data),
            "total_checks": total_checks,
            "type_errors": type_errors,
            "type_accuracy": type_accuracy
        }
    
    @staticmethod
    def validate_email(email: str) -> bool:
        """Validate email address format"""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email))
    
    @staticmethod
    def validate_url(url: str) -> bool:
        """Validate URL format"""
        pattern = r'^(https?|ftp)://[^\s/$.?#].[^\s]*$'
        return bool(re.match(pattern, url))
    
    @staticmethod
    def validate_phone(phone: str) -> bool:
        """Validate phone number format (international)"""
        # Basic international phone validation
        pattern = r'^\+?[1-9]\d{1,14}$'
        return bool(re.match(pattern, phone))