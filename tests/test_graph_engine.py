"""
Tests for Graph Engine
"""

import pytest
import json
from pathlib import Path
import tempfile
import numpy as np

from src.graph_engine.graph_builder import GraphEngine, StructureSchema
from src.graph_engine.graph_loader import GraphLoader
from src.graph_engine.graph_query import GraphQuery
from src.graph_engine.node_embeddings import NodeEmbedder
from src.graph_engine.edge_embeddings import EdgeEmbedder


class TestGraphEngine:
    """Test GraphEngine basic functionality"""
    
    def setup_method(self):
        """Setup test fixture"""
        self.graph = GraphEngine()
    
    def test_create_node(self):
        """Test node creation"""
        node_id = self.graph.create_node("Test", {"name": "Test Node"})
        
        assert node_id is not None
        assert self.graph.get_node(node_id) is not None
        assert self.graph.get_node(node_id).label == "Test"
        assert self.graph.get_node(node_id).properties["name"] == "Test Node"
    
    def test_update_node(self):
        """Test node update"""
        node_id = self.graph.create_node("Test", {"name": "Original"})
        self.graph.update_node(node_id, {"name": "Updated", "new_prop": "value"})
        
        node = self.graph.get_node(node_id)
        assert node.properties["name"] == "Updated"
        assert node.properties["new_prop"] == "value"
    
    def test_delete_node(self):
        """Test node deletion"""
        node_id = self.graph.create_node("Test", {})
        assert self.graph.get_node(node_id) is not None
        
        self.graph.delete_node(node_id)
        assert self.graph.get_node(node_id) is None
    
    def test_create_edge(self):
        """Test edge creation"""
        node1 = self.graph.create_node("Test", {})
        node2 = self.graph.create_node("Test", {})
        
        edge_id = self.graph.create_edge("related", node1, node2, {"weight": 1.0})
        
        assert edge_id is not None
        edge = self.graph.get_edge(edge_id)
        assert edge is not None
        assert edge.label == "related"
        assert edge.source == node1
        assert edge.target == node2
        assert edge.properties["weight"] == 1.0
    
    def test_find_nodes(self):
        """Test node finding"""
        node1 = self.graph.create_node("TypeA", {"color": "red"})
        node2 = self.graph.create_node("TypeB", {"color": "blue"})
        node3 = self.graph.create_node("TypeA", {"color": "green"})
        
        type_a_nodes = self.graph.find_nodes(label="TypeA")
        assert len(type_a_nodes) == 2
        assert node1 in type_a_nodes
        assert node3 in type_a_nodes
        
        red_nodes = self.graph.find_nodes(properties={"color": "red"})
        assert len(red_nodes) == 1
        assert node1 in red_nodes
    
    def test_neighbors(self):
        """Test neighbor finding"""
        node1 = self.graph.create_node("Test", {})
        node2 = self.graph.create_node("Test", {})
        node3 = self.graph.create_node("Test", {})
        
        self.graph.create_edge("edge1", node1, node2)
        self.graph.create_edge("edge2", node2, node3)
        
        neighbors = self.graph.neighbors(node2)
        assert len(neighbors) == 2
        assert node1 in neighbors
        assert node3 in neighbors
    
    def test_subgraph(self):
        """Test subgraph extraction"""
        # Create a chain: node1 -> node2 -> node3 -> node4
        nodes = [self.graph.create_node("Test", {}) for _ in range(4)]
        
        for i in range(3):
            self.graph.create_edge("next", nodes[i], nodes[i + 1])
        
        # Extract subgraph around node2 with depth 1
        subgraph = self.graph.subgraph([nodes[1]], depth=1)
        
        subgraph_nodes = subgraph.find_nodes()
        assert len(subgraph_nodes) == 3  # node1, node2, node3
        assert nodes[0] in subgraph_nodes
        assert nodes[1] in subgraph_nodes
        assert nodes[2] in subgraph_nodes
    
    def test_validation(self):
        """Test graph validation"""
        schema = StructureSchema(
            allowed_node_labels=["Person", "Place"],
            allowed_edge_labels=["knows", "located_at"],
            edge_label_constraints=[
                {"label": "knows", "from_label": "Person", "to_label": "Person"},
                {"label": "located_at", "from_label": "Person", "to_label": "Place"}
            ],
            required_props={"Person": ["name"]}
        )
        
        graph = GraphEngine(schema)
        
        # Create valid nodes and edges
        person1 = graph.create_node("Person", {"name": "Alice"})
        person2 = graph.create_node("Person", {"name": "Bob"})
        place = graph.create_node("Place", {})
        
        graph.create_edge("knows", person1, person2)
        graph.create_edge("located_at", person1, place)
        
        validation = graph.validate_structure()
        assert validation["ok"] is True
    
    def test_json_serialization(self):
        """Test JSON serialization/deserialization"""
        # Create a simple graph
        node_id = self.graph.create_node("Test", {"name": "Test Node"})
        edge_id = self.graph.create_edge("related", node_id, node_id, {"weight": 1.0})
        
        # Export to JSON
        json_data = self.graph.to_json()
        
        # Create new graph from JSON
        new_graph = GraphEngine()
        new_graph.from_json(json_data)
        
        # Verify data matches
        new_node = new_graph.get_node(node_id)
        assert new_node is not None
        assert new_node.label == "Test"
        assert new_node.properties["name"] == "Test Node"
        
        new_edge = new_graph.get_edge(edge_id)
        assert new_edge is not None
        assert new_edge.label == "related"
        assert new_edge.properties["weight"] == 1.0


class TestGraphLoader:
    """Test GraphLoader functionality"""
    
    def test_csv_roundtrip(self):
        """Test CSV save/load roundtrip"""
        with tempfile.TemporaryDirectory() as tmpdir:
            nodes_file = Path(tmpdir) / "nodes.csv"
            edges_file = Path(tmpdir) / "edges.csv"
            
            # Create test graph
            graph = GraphEngine()
            node1 = graph.create_node("TypeA", {"name": "Node1", "value": 10})
            node2 = graph.create_node("TypeB", {"name": "Node2", "color": "blue"})
            edge = graph.create_edge("related", node1, node2, {"weight": 0.5})
            
            # Save to CSV
            GraphLoader.to_csv(graph, nodes_file, edges_file)
            
            # Load from CSV
            loaded_graph = GraphLoader.from_csv(nodes_file, edges_file)
            
            # Verify data
            assert len(loaded_graph.find_nodes()) == 2
            assert len(loaded_graph.find_edges()) == 1
            
            loaded_node1 = loaded_graph.get_node(node1)
            assert loaded_node1.properties["name"] == "Node1"
            assert loaded_node1.properties["value"] == 10
    
    def test_json_roundtrip(self):
        """Test JSON save/load roundtrip"""
        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "graph.json"
            
            # Create test graph
            graph = GraphEngine()
            node = graph.create_node("Test", {"name": "Test Node"})
            
            # Save to JSON
            GraphLoader.to_json(graph, json_file)
            
            # Load from JSON
            loaded_graph = GraphLoader.from_json(json_file)
            
            # Verify data
            assert len(loaded_graph.find_nodes()) == 1
            loaded_node = loaded_graph.get_node(node)
            assert loaded_node.properties["name"] == "Test Node"


class TestGraphQuery:
    """Test GraphQuery functionality"""
    
    def setup_method(self):
        """Setup test fixture"""
        self.graph = GraphEngine()
        
        # Create a simple graph: A -> B -> C -> D, with A -> C shortcut
        self.nodes = {}
        for name in ["A", "B", "C", "D"]:
            node_id = self.graph.create_node("Node", {"name": name})
            self.nodes[name] = node_id
        
        self.graph.create_edge("next", self.nodes["A"], self.nodes["B"])
        self.graph.create_edge("next", self.nodes["B"], self.nodes["C"])
        self.graph.create_edge("next", self.nodes["C"], self.nodes["D"])
        self.graph.create_edge("shortcut", self.nodes["A"], self.nodes["C"])
        
        self.query = GraphQuery(self.graph)
    
    def test_find_paths(self):
        """Test path finding"""
        paths = self.query.find_paths(self.nodes["A"], self.nodes["D"], max_paths=2)
        
        assert len(paths) > 0
        # Should find at least A->B->C->D
        assert len(paths[0]) == 4
    
    def test_reachability_analysis(self):
        """Test reachability analysis"""
        analysis = self.query.reachability_analysis(self.nodes["A"], max_hops=2)
        
        assert analysis["start_node"] == self.nodes["A"]
        assert len(analysis["reachable_nodes"]) > 0
        assert self.nodes["B"] in analysis["reachable_nodes"]
        assert self.nodes["C"] in analysis["reachable_nodes"]


class TestEmbeddings:
    """Test embedding functionality"""
    
    def setup_method(self):
        """Setup test fixture"""
        self.graph = GraphEngine()
        
        # Create test nodes
        self.node_ids = []
        for i in range(5):
            node_id = self.graph.create_node(
                "Test", 
                {"name": f"Node{i}", "value": i}
            )
            self.node_ids.append(node_id)
        
        # Create test edges
        for i in range(4):
            self.graph.create_edge(
                "related",
                self.node_ids[i],
                self.node_ids[i + 1],
                {"weight": 0.5}
            )
    
    def test_node_embeddings(self):
        """Test node embedding generation"""
        embedder = NodeEmbedder()
        embeddings = embedder.embed_graph(self.graph)
        
        assert len(embeddings) == len(self.node_ids)
        
        for node_id in self.node_ids:
            assert node_id in embeddings
            emb = embeddings[node_id]
            assert isinstance(emb, np.ndarray)
            assert emb.shape[0] > 0  # Non-zero dimension
    
    def test_edge_embeddings(self):
        """Test edge embedding generation"""
        node_embedder = NodeEmbedder()
        edge_embedder = EdgeEmbedder(node_embedder)
        
        embeddings = edge_embedder.embed_graph_edges(self.graph)
        
        # Should have embeddings for all edges
        assert len(embeddings) == 4
        
        for edge_id in embeddings:
            emb = embeddings[edge_id]
            assert isinstance(emb, np.ndarray)
            assert emb.shape[0] > 0
    
    def test_similarity_finding(self):
        """Test finding similar edges"""
        node_embedder = NodeEmbedder()
        edge_embedder = EdgeEmbedder(node_embedder)
        
        # Get all edges
        edges = list(self.graph.find_edges())
        if len(edges) > 1:
            edge_id = edges[0]
            
            similar = edge_embedder.find_similar_edges(
                edge_id, self.graph, top_k=2
            )
            
            # Should return some results
            assert len(similar) <= 2
            if similar:
                assert isinstance(similar[0][0], str)  # edge ID
                assert isinstance(similar[0][1], float)  # similarity score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])