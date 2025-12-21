"""
Graph Builder: Core graph construction and operations
"""

from typing import Dict, List, Optional, Any, Set, Tuple
from dataclasses import dataclass, asdict
import uuid
import json
from enum import Enum
import networkx as nx
from pydantic import BaseModel, Field, validator
import logging

logger = logging.getLogger(__name__)


class Direction(str, Enum):
    IN = "in"
    OUT = "out"
    BOTH = "both"


class NodeType(BaseModel):
    """Node type definition"""
    label: str
    properties: Dict[str, str] = Field(default_factory=dict)  # prop_name: type
    required_props: List[str] = Field(default_factory=list)


class EdgeType(BaseModel):
    """Edge type definition"""
    label: str
    from_type: str
    to_type: str
    properties: Dict[str, str] = Field(default_factory=dict)
    directed: bool = True


@dataclass
class Node:
    """Graph node representation"""
    id: str
    label: str
    properties: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "properties": self.properties
        }


@dataclass
class Edge:
    """Graph edge representation"""
    id: str
    label: str
    source: str
    target: str
    properties: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "source": self.source,
            "target": self.target,
            "properties": self.properties
        }


class GraphSnapshot(BaseModel):
    """Serializable graph snapshot"""
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    metadata: Dict[str, Any] = Field(default_factory=dict)


class StructureSchema(BaseModel):
    """Graph structure validation schema"""
    allowed_node_labels: List[str] = Field(default_factory=list)
    allowed_edge_labels: List[str] = Field(default_factory=list)
    edge_label_constraints: List[Dict[str, str]] = Field(default_factory=list)
    required_props: Dict[str, List[str]] = Field(default_factory=dict)


class GraphEngine:
    """
    Domain-agnostic graph engine for KG operations
    """
    
    def __init__(self, schema: Optional[StructureSchema] = None):
        self.graph = nx.MultiDiGraph()
        self.schema = schema or StructureSchema()
        self.node_index: Dict[str, Node] = {}
        self.edge_index: Dict[str, Edge] = {}
        logger.info("GraphEngine initialized")
    
    def create_node(self, label: str, properties: Optional[Dict[str, Any]] = None, 
                   node_id: Optional[str] = None) -> str:
        """
        Create a new node in the graph
        
        Args:
            label: Node type/label
            properties: Node properties
            node_id: Optional custom ID
            
        Returns:
            Node ID
        """
        # Validate label
        if self.schema.allowed_node_labels and label not in self.schema.allowed_node_labels:
            raise ValueError(f"Node label '{label}' not in allowed labels")
        
        # Generate ID if not provided
        node_id = node_id or f"node_{uuid.uuid4().hex[:8]}"
        
        # Validate unique ID
        if node_id in self.node_index:
            raise ValueError(f"Node with ID '{node_id}' already exists")
        
        # Create node
        properties = properties or {}
        node = Node(id=node_id, label=label, properties=properties)
        
        # Add to graph and index
        self.graph.add_node(node_id, label=label, **properties)
        self.node_index[node_id] = node
        
        logger.debug(f"Created node: {node_id} ({label})")
        return node_id
    
    def update_node(self, node_id: str, properties: Dict[str, Any]) -> None:
        """
        Update node properties
        
        Args:
            node_id: Node ID to update
            properties: Properties to update/add
        """
        if node_id not in self.node_index:
            raise ValueError(f"Node '{node_id}' not found")
        
        node = self.node_index[node_id]
        node.properties.update(properties)
        
        # Update networkx graph
        for key, value in properties.items():
            self.graph.nodes[node_id][key] = value
        
        logger.debug(f"Updated node: {node_id}")
    
    def delete_node(self, node_id: str) -> None:
        """
        Delete a node and all connected edges
        
        Args:
            node_id: Node ID to delete
        """
        if node_id not in self.node_index:
            raise ValueError(f"Node '{node_id}' not found")
        
        # Remove from graph
        self.graph.remove_node(node_id)
        
        # Remove from index
        del self.node_index[node_id]
        
        # Remove connected edges from index
        edges_to_remove = []
        for edge_id, edge in self.edge_index.items():
            if edge.source == node_id or edge.target == node_id:
                edges_to_remove.append(edge_id)
        
        for edge_id in edges_to_remove:
            del self.edge_index[edge_id]
        
        logger.debug(f"Deleted node: {node_id}")
    
    def create_edge(self, label: str, source: str, target: str, 
                   properties: Optional[Dict[str, Any]] = None, 
                   edge_id: Optional[str] = None) -> str:
        """
        Create a new edge between nodes
        
        Args:
            label: Edge type/label
            source: Source node ID
            target: Target node ID
            properties: Edge properties
            edge_id: Optional custom ID
            
        Returns:
            Edge ID
        """
        # Validate nodes exist
        if source not in self.node_index:
            raise ValueError(f"Source node '{source}' not found")
        if target not in self.node_index:
            raise ValueError(f"Target node '{target}' not found")
        
        # Validate label
        if self.schema.allowed_edge_labels and label not in self.schema.allowed_edge_labels:
            raise ValueError(f"Edge label '{label}' not in allowed labels")
        
        # Validate edge constraints
        source_label = self.node_index[source].label
        target_label = self.node_index[target].label
        
        for constraint in self.schema.edge_label_constraints:
            if (constraint.get('label') == label and 
                (constraint.get('from_label') != source_label or 
                 constraint.get('to_label') != target_label)):
                raise ValueError(
                    f"Edge constraint violation: {label} requires "
                    f"from:{constraint['from_label']}→to:{constraint['to_label']}, "
                    f"got from:{source_label}→to:{target_label}"
                )
        
        # Generate ID if not provided
        edge_id = edge_id or f"edge_{uuid.uuid4().hex[:8]}"
        
        # Validate unique ID
        if edge_id in self.edge_index:
            raise ValueError(f"Edge with ID '{edge_id}' already exists")
        
        # Create edge
        properties = properties or {}
        edge = Edge(id=edge_id, label=label, source=source, 
                   target=target, properties=properties)
        
        # Add to graph and index
        self.graph.add_edge(source, target, key=edge_id, label=label, **properties)
        self.edge_index[edge_id] = edge
        
        logger.debug(f"Created edge: {edge_id} ({label}) from {source} to {target}")
        return edge_id
    
    def update_edge(self, edge_id: str, properties: Dict[str, Any]) -> None:
        """
        Update edge properties
        
        Args:
            edge_id: Edge ID to update
            properties: Properties to update/add
        """
        if edge_id not in self.edge_index:
            raise ValueError(f"Edge '{edge_id}' not found")
        
        edge = self.edge_index[edge_id]
        edge.properties.update(properties)
        
        # Update networkx graph
        # Note: networkx doesn't easily support updating edge attributes by key
        # We'll remove and re-add the edge
        self.graph.remove_edge(edge.source, edge.target, key=edge_id)
        self.graph.add_edge(edge.source, edge.target, key=edge_id, 
                           label=edge.label, **edge.properties)
        
        logger.debug(f"Updated edge: {edge_id}")
    
    def delete_edge(self, edge_id: str) -> None:
        """
        Delete an edge
        
        Args:
            edge_id: Edge ID to delete
        """
        if edge_id not in self.edge_index:
            raise ValueError(f"Edge '{edge_id}' not found")
        
        edge = self.edge_index[edge_id]
        
        # Remove from graph
        if self.graph.has_edge(edge.source, edge.target, key=edge_id):
            self.graph.remove_edge(edge.source, edge.target, key=edge_id)
        
        # Remove from index
        del self.edge_index[edge_id]
        
        logger.debug(f"Deleted edge: {edge_id}")
    
    def get_node(self, node_id: str) -> Optional[Node]:
        """
        Get node by ID
        
        Args:
            node_id: Node ID
            
        Returns:
            Node object or None
        """
        return self.node_index.get(node_id)
    
    def get_edge(self, edge_id: str) -> Optional[Edge]:
        """
        Get edge by ID
        
        Args:
            edge_id: Edge ID
            
        Returns:
            Edge object or None
        """
        return self.edge_index.get(edge_id)
    
    def find_nodes(self, label: Optional[str] = None, 
                  properties: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Find nodes by label and/or properties
        
        Args:
            label: Node label to filter by
            properties: Properties to match
            
        Returns:
            List of node IDs
        """
        results = []
        
        for node_id, node in self.node_index.items():
            # Filter by label
            if label and node.label != label:
                continue
            
            # Filter by properties
            if properties:
                match = True
                for key, value in properties.items():
                    if node.properties.get(key) != value:
                        match = False
                        break
                if not match:
                    continue
            
            results.append(node_id)
        
        return results
    
    def find_edges(self, label: Optional[str] = None, source: Optional[str] = None,
                  target: Optional[str] = None, properties: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        Find edges by criteria
        
        Args:
            label: Edge label to filter by
            source: Source node ID
            target: Target node ID
            properties: Properties to match
            
        Returns:
            List of edge IDs
        """
        results = []
        
        for edge_id, edge in self.edge_index.items():
            # Filter by label
            if label and edge.label != label:
                continue
            
            # Filter by source/target
            if source and edge.source != source:
                continue
            if target and edge.target != target:
                continue
            
            # Filter by properties
            if properties:
                match = True
                for key, value in properties.items():
                    if edge.properties.get(key) != value:
                        match = False
                        break
                if not match:
                    continue
            
            results.append(edge_id)
        
        return results
    
    def neighbors(self, node_id: str, direction: Direction = Direction.BOTH,
                 edge_label: Optional[str] = None) -> List[str]:
        """
        Get neighboring nodes
        
        Args:
            node_id: Central node ID
            direction: Direction of edges to follow
            edge_label: Filter by edge label
            
        Returns:
            List of neighboring node IDs
        """
        if node_id not in self.node_index:
            raise ValueError(f"Node '{node_id}' not found")
        
        neighbors = set()
        
        if direction in [Direction.IN, Direction.BOTH]:
            for _, source, key in self.graph.in_edges(node_id, keys=True):
                edge = self.edge_index.get(key)
                if edge and (not edge_label or edge.label == edge_label):
                    neighbors.add(source)
        
        if direction in [Direction.OUT, Direction.BOTH]:
            for _, target, key in self.graph.out_edges(node_id, keys=True):
                edge = self.edge_index.get(key)
                if edge and (not edge_label or edge.label == edge_label):
                    neighbors.add(target)
        
        return list(neighbors)
    
    def shortest_path(self, source: str, target: str, 
                     edge_labels: Optional[List[str]] = None) -> Optional[List[str]]:
        """
        Find shortest path between nodes
        
        Args:
            source: Start node ID
            target: End node ID
            edge_labels: Only use edges with these labels
            
        Returns:
            List of node IDs in path, or None if no path exists
        """
        if source not in self.node_index:
            raise ValueError(f"Source node '{source}' not found")
        if target not in self.node_index:
            raise ValueError(f"Target node '{target}' not found")
        
        try:
            # Create a filtered graph if edge labels specified
            if edge_labels:
                filtered_edges = []
                for edge_id, edge in self.edge_index.items():
                    if edge.label in edge_labels:
                        filtered_edges.append((edge.source, edge.target))
                
                # Create temporary graph
                G_filtered = nx.DiGraph()
                G_filtered.add_nodes_from(self.graph.nodes())
                G_filtered.add_edges_from(filtered_edges)
                path = nx.shortest_path(G_filtered, source=source, target=target)
            else:
                path = nx.shortest_path(self.graph, source=source, target=target)
            
            return path
        except nx.NetworkXNoPath:
            return None
    
    def subgraph(self, seed_nodes: List[str], depth: int = 1,
                edge_labels: Optional[List[str]] = None, 
                max_nodes: Optional[int] = None) -> 'GraphEngine':
        """
        Extract subgraph around seed nodes
        
        Args:
            seed_nodes: Starting node IDs
            depth: Maximum distance from seeds
            edge_labels: Only include edges with these labels
            max_nodes: Maximum nodes in subgraph
            
        Returns:
            New GraphEngine instance with subgraph
        """
        # Validate seeds
        for node_id in seed_nodes:
            if node_id not in self.node_index:
                raise ValueError(f"Seed node '{node_id}' not found")
        
        # BFS traversal
        visited = set()
        queue = [(node_id, 0) for node_id in seed_nodes]
        
        subgraph = GraphEngine(schema=self.schema)
        
        while queue and (max_nodes is None or len(subgraph.node_index) < max_nodes):
            node_id, current_depth = queue.pop(0)
            
            if node_id in visited or current_depth > depth:
                continue
            
            visited.add(node_id)
            
            # Add node to subgraph
            node = self.node_index[node_id]
            subgraph.create_node(node.label, node.properties.copy(), node_id)
            
            if current_depth < depth:
                # Add edges and neighbors
                edges = self.find_edges(source=node_id) + self.find_edges(target=node_id)
                
                for edge_id in edges:
                    edge = self.edge_index[edge_id]
                    
                    # Filter by edge labels
                    if edge_labels and edge.label not in edge_labels:
                        continue
                    
                    # Ensure both nodes exist
                    source_exists = edge.source in subgraph.node_index or edge.source in visited
                    target_exists = edge.target in subgraph.node_index or edge.target in visited
                    
                    if not source_exists and edge.source not in queue:
                        queue.append((edge.source, current_depth + 1))
                    if not target_exists and edge.target not in queue:
                        queue.append((edge.target, current_depth + 1))
                    
                    # Add edge to subgraph if both nodes are/will be included
                    if source_exists and target_exists:
                        try:
                            subgraph.create_edge(edge.label, edge.source, edge.target, 
                                               edge.properties.copy(), edge_id)
                        except ValueError:
                            # Edge might already exist or constraints violated
                            pass
        
        return subgraph
    
    def validate_structure(self) -> Dict[str, Any]:
        """
        Validate graph structure against schema
        
        Returns:
            Dictionary with validation results
        """
        issues = []
        
        # Check allowed node labels
        if self.schema.allowed_node_labels:
            for node_id, node in self.node_index.items():
                if node.label not in self.schema.allowed_node_labels:
                    issues.append(f"Node {node_id} has disallowed label: {node.label}")
        
        # Check allowed edge labels
        if self.schema.allowed_edge_labels:
            for edge_id, edge in self.edge_index.items():
                if edge.label not in self.schema.allowed_edge_labels:
                    issues.append(f"Edge {edge_id} has disallowed label: {edge.label}")
        
        # Check edge constraints
        for constraint in self.schema.edge_label_constraints:
            for edge_id, edge in self.edge_index.items():
                if edge.label == constraint.get('label'):
                    source_node = self.node_index.get(edge.source)
                    target_node = self.node_index.get(edge.target)
                    
                    if source_node and target_node:
                        if (source_node.label != constraint.get('from_label') or 
                            target_node.label != constraint.get('to_label')):
                            issues.append(
                                f"Edge {edge_id} violates constraint: {edge.label} requires "
                                f"from:{constraint['from_label']}→to:{constraint['to_label']}, "
                                f"got from:{source_node.label}→to:{target_node.label}"
                            )
        
        # Check required properties
        for label, required_props in self.schema.required_props.items():
            for node_id, node in self.node_index.items():
                if node.label == label:
                    for prop in required_props:
                        if prop not in node.properties:
                            issues.append(f"Node {node_id} ({label}) missing required property: {prop}")
        
        # Check for dangling edges
        for edge_id, edge in self.edge_index.items():
            if edge.source not in self.node_index:
                issues.append(f"Edge {edge_id} has dangling source: {edge.source}")
            if edge.target not in self.node_index:
                issues.append(f"Edge {edge_id} has dangling target: {edge.target}")
        
        # Check for cycles (optional)
        try:
            cycles = list(nx.simple_cycles(self.graph))
            if cycles:
                issues.append(f"Graph contains {len(cycles)} cycle(s)")
        except:
            pass  # NetworkX might fail on large graphs
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "stats": {
                "nodes": len(self.node_index),
                "edges": len(self.edge_index),
                "connected_components": nx.number_weakly_connected_components(self.graph)
            }
        }
    
    def to_json(self) -> Dict[str, Any]:
        """
        Export graph to JSON-serializable format
        
        Returns:
            Dictionary representation
        """
        nodes = [node.to_dict() for node in self.node_index.values()]
        edges = [edge.to_dict() for edge in self.edge_index.values()]
        
        return {
            "nodes": nodes,
            "edges": edges,
            "schema": self.schema.dict(),
            "metadata": {
                "version": "1.0",
                "node_count": len(nodes),
                "edge_count": len(edges)
            }
        }
    
    def from_json(self, data: Dict[str, Any]) -> None:
        """
        Import graph from JSON data
        
        Args:
            data: Dictionary with nodes and edges
        """
        self.clear()
        
        # Update schema if provided
        if "schema" in data:
            self.schema = StructureSchema(**data["schema"])
        
        # Add nodes
        for node_data in data.get("nodes", []):
            self.create_node(
                label=node_data["label"],
                properties=node_data.get("properties", {}),
                node_id=node_data["id"]
            )
        
        # Add edges
        for edge_data in data.get("edges", []):
            self.create_edge(
                label=edge_data["label"],
                source=edge_data["source"],
                target=edge_data["target"],
                properties=edge_data.get("properties", {}),
                edge_id=edge_data["id"]
            )
        
        logger.info(f"Loaded graph with {len(self.node_index)} nodes and {len(self.edge_index)} edges")
    
    def clear(self) -> None:
        """Clear the graph"""
        self.graph.clear()
        self.node_index.clear()
        self.edge_index.clear()
        logger.info("Graph cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get graph statistics
        
        Returns:
            Dictionary with various statistics
        """
        return {
            "nodes": len(self.node_index),
            "edges": len(self.edge_index),
            "node_labels": {
                label: len(self.find_nodes(label=label))
                for label in set(node.label for node in self.node_index.values())
            },
            "edge_labels": {
                label: len(self.find_edges(label=label))
                for label in set(edge.label for edge in self.edge_index.values())
            },
            "density": nx.density(self.graph) if self.graph else 0,
            "is_dag": nx.is_directed_acyclic_graph(self.graph),
            "connected_components": nx.number_weakly_connected_components(self.graph),
            "average_degree": sum(dict(self.graph.degree()).values()) / len(self.node_index) if self.node_index else 0
        }