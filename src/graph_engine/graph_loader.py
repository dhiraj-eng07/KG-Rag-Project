"""
Graph Loader: Load and save graphs from various formats
"""

import json
import yaml
import csv
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
import logging
from .graph_builder import GraphEngine, StructureSchema

logger = logging.getLogger(__name__)


class GraphLoader:
    """
    Load and save graphs from various file formats
    """
    
    @staticmethod
    def from_json(filepath: Union[str, Path]) -> GraphEngine:
        """
        Load graph from JSON file
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            GraphEngine instance
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"JSON file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        graph = GraphEngine()
        graph.from_json(data)
        
        logger.info(f"Loaded graph from JSON: {filepath}")
        return graph
    
    @staticmethod
    def to_json(graph: GraphEngine, filepath: Union[str, Path]) -> None:
        """
        Save graph to JSON file
        
        Args:
            graph: GraphEngine instance
            filepath: Path to save JSON file
        """
        filepath = Path(filepath)
        data = graph.to_json()
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Saved graph to JSON: {filepath}")
    
    @staticmethod
    def from_csv(nodes_file: Union[str, Path], edges_file: Union[str, Path],
                schema: Optional[StructureSchema] = None) -> GraphEngine:
        """
        Load graph from CSV files
        
        Args:
            nodes_file: Path to nodes CSV
            edges_file: Path to edges CSV
            schema: Optional schema for validation
            
        Returns:
            GraphEngine instance
        """
        nodes_file = Path(nodes_file)
        edges_file = Path(edges_file)
        
        if not nodes_file.exists():
            raise FileNotFoundError(f"Nodes CSV not found: {nodes_file}")
        if not edges_file.exists():
            raise FileNotFoundError(f"Edges CSV not found: {edges_file}")
        
        graph = GraphEngine(schema=schema)
        
        # Load nodes
        with open(nodes_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                node_id = row.get('id', '')
                label = row.get('label', '')
                
                if not node_id or not label:
                    continue
                
                # Extract properties (all columns except id and label)
                properties = {}
                for key, value in row.items():
                    if key not in ['id', 'label'] and value:
                        # Try to parse JSON for complex values
                        if value.startswith('{') or value.startswith('['):
                            try:
                                properties[key] = json.loads(value)
                            except:
                                properties[key] = value
                        else:
                            properties[key] = value
                
                try:
                    graph.create_node(label, properties, node_id)
                except ValueError as e:
                    logger.warning(f"Skipping node {node_id}: {e}")
        
        # Load edges
        with open(edges_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                edge_id = row.get('id', '')
                label = row.get('label', '')
                source = row.get('source', '')
                target = row.get('target', '')
                
                if not all([edge_id, label, source, target]):
                    continue
                
                # Extract properties
                properties = {}
                for key, value in row.items():
                    if key not in ['id', 'label', 'source', 'target'] and value:
                        if value.startswith('{') or value.startswith('['):
                            try:
                                properties[key] = json.loads(value)
                            except:
                                properties[key] = value
                        else:
                            properties[key] = value
                
                try:
                    graph.create_edge(label, source, target, properties, edge_id)
                except ValueError as e:
                    logger.warning(f"Skipping edge {edge_id}: {e}")
        
        logger.info(f"Loaded graph from CSV: {len(graph.node_index)} nodes, {len(graph.edge_index)} edges")
        return graph
    
    @staticmethod
    def to_csv(graph: GraphEngine, nodes_file: Union[str, Path], 
              edges_file: Union[str, Path]) -> None:
        """
        Save graph to CSV files
        
        Args:
            graph: GraphEngine instance
            nodes_file: Path to save nodes CSV
            edges_file: Path to save edges CSV
        """
        nodes_file = Path(nodes_file)
        edges_file = Path(edges_file)
        
        # Save nodes
        if graph.node_index:
            # Collect all property keys
            all_props = set()
            for node in graph.node_index.values():
                all_props.update(node.properties.keys())
            
            fieldnames = ['id', 'label'] + sorted(all_props)
            
            with open(nodes_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for node in graph.node_index.values():
                    row = {'id': node.id, 'label': node.label}
                    row.update(node.properties)
                    writer.writerow(row)
        
        # Save edges
        if graph.edge_index:
            # Collect all property keys
            all_props = set()
            for edge in graph.edge_index.values():
                all_props.update(edge.properties.keys())
            
            fieldnames = ['id', 'label', 'source', 'target'] + sorted(all_props)
            
            with open(edges_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for edge in graph.edge_index.values():
                    row = {
                        'id': edge.id,
                        'label': edge.label,
                        'source': edge.source,
                        'target': edge.target
                    }
                    row.update(edge.properties)
                    writer.writerow(row)
        
        logger.info(f"Saved graph to CSV: {nodes_file}, {edges_file}")
    
    @staticmethod
    def from_yaml(filepath: Union[str, Path]) -> GraphEngine:
        """
        Load graph from YAML file
        
        Args:
            filepath: Path to YAML file
            
        Returns:
            GraphEngine instance
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"YAML file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        
        graph = GraphEngine()
        graph.from_json(data)  # YAML data should have same structure as JSON
        
        logger.info(f"Loaded graph from YAML: {filepath}")
        return graph
    
    @staticmethod
    def to_yaml(graph: GraphEngine, filepath: Union[str, Path]) -> None:
        """
        Save graph to YAML file
        
        Args:
            graph: GraphEngine instance
            filepath: Path to save YAML file
        """
        filepath = Path(filepath)
        data = graph.to_json()
        
        with open(filepath, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        
        logger.info(f"Saved graph to YAML: {filepath}")
    
    @staticmethod
    def from_networkx(nx_graph: Any) -> GraphEngine:
        """
        Convert NetworkX graph to GraphEngine
        
        Args:
            nx_graph: NetworkX graph
            
        Returns:
            GraphEngine instance
        """
        graph = GraphEngine()
        
        # Add nodes
        for node_id, node_data in nx_graph.nodes(data=True):
            label = node_data.pop('label', 'Node')
            graph.create_node(label, node_data, str(node_id))
        
        # Add edges
        for source, target, edge_data in nx_graph.edges(data=True):
            label = edge_data.pop('label', 'Edge')
            edge_id = edge_data.pop('key', f"edge_{source}_{target}")
            graph.create_edge(label, str(source), str(target), edge_data, edge_id)
        
        logger.info(f"Converted NetworkX graph with {len(graph.node_index)} nodes")
        return graph
    
    @staticmethod
    def to_networkx(graph: GraphEngine) -> Any:
        """
        Convert GraphEngine to NetworkX MultiDiGraph
        
        Args:
            graph: GraphEngine instance
            
        Returns:
            NetworkX MultiDiGraph
        """
        import networkx as nx
        
        nx_graph = nx.MultiDiGraph()
        
        # Add nodes
        for node in graph.node_index.values():
            attrs = node.properties.copy()
            attrs['label'] = node.label
            nx_graph.add_node(node.id, **attrs)
        
        # Add edges
        for edge in graph.edge_index.values():
            attrs = edge.properties.copy()
            attrs['label'] = edge.label
            nx_graph.add_edge(edge.source, edge.target, key=edge.id, **attrs)
        
        return nx_graph