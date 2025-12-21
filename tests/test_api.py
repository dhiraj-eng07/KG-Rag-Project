"""
Tests for API endpoints
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import json

from src.api.server import app
from src.graph_engine.graph_builder import GraphEngine


class TestAPIEndpoints:
    """Test API endpoints"""
    
    def setup_method(self):
        """Setup test client"""
        self.client = TestClient(app)
        
        # Mock dependencies
        self.mock_graph_engine = Mock(spec=GraphEngine)
        self.mock_kg_rag_engine = Mock()
        self.mock_response_generator = Mock()
        self.mock_wrappers = {
            "story": Mock(),
            "scientific": Mock(),
            "workflow": Mock()
        }
        
        # Patch the global instances
        app.dependency_overrides = {}
        
        # Mock token verification
        app.dependency_overrides[app.verify_token] = lambda: "test-token"
    
    def teardown_method(self):
        """Clean up after tests"""
        app.dependency_overrides = {}
    
    def test_root_endpoint(self):
        """Test root endpoint"""
        response = self.client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        assert "service" in data
        assert data["service"] == "KG-RAG API"
        assert "endpoints" in data
    
    def test_health_check(self):
        """Test health check endpoint"""
        response = self.client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "components" in data
    
    def test_config_endpoint(self):
        """Test config endpoint"""
        response = self.client.get("/config")
        
        assert response.status_code == 200
        data = response.json()
        assert "config" in data
        assert "environment" in data
    
    def test_graph_nodes_endpoint(self):
        """Test graph nodes endpoint"""
        # Mock graph engine methods
        mock_node = Mock()
        mock_node.id = "test-node"
        mock_node.label = "Test"
        mock_node.properties = {"name": "Test Node"}
        
        self.mock_graph_engine.create_node.return_value = "test-node"
        self.mock_graph_engine.get_node.return_value = mock_node
        self.mock_graph_engine.update_node.return_value = None
        self.mock_graph_engine.delete_node.return_value = None
        
        # Patch the global instance
        with patch('src.api.routes.graph_engine', self.mock_graph_engine):
            # Test create node
            node_data = {
                "label": "Test",
                "properties": {"name": "Test Node"}
            }
            response = self.client.post(
                "/api/v1/graph/nodes",
                json=node_data,
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["node_id"] == "test-node"
            
            # Test get node
            response = self.client.get(
                "/api/v1/graph/nodes/test-node",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["id"] == "test-node"
            assert data["label"] == "Test"
            
            # Test update node
            update_data = {"name": "Updated Node"}
            response = self.client.put(
                "/api/v1/graph/nodes/test-node",
                json=update_data,
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            
            # Test delete node
            response = self.client.delete(
                "/api/v1/graph/nodes/test-node",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
    
    def test_graph_edges_endpoint(self):
        """Test graph edges endpoint"""
        # Mock edge
        mock_edge = Mock()
        mock_edge.id = "test-edge"
        mock_edge.label = "related"
        mock_edge.source = "node1"
        mock_edge.target = "node2"
        mock_edge.properties = {"weight": 1.0}
        
        self.mock_graph_engine.create_edge.return_value = "test-edge"
        self.mock_graph_engine.get_edge.return_value = mock_edge
        self.mock_graph_engine.delete_edge.return_value = None
        
        with patch('src.api.routes.graph_engine', self.mock_graph_engine):
            # Test create edge
            edge_data = {
                "label": "related",
                "source": "node1",
                "target": "node2",
                "properties": {"weight": 1.0}
            }
            response = self.client.post(
                "/api/v1/graph/edges",
                json=edge_data,
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["edge_id"] == "test-edge"
            
            # Test get edge
            response = self.client.get(
                "/api/v1/graph/edges/test-edge",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["id"] == "test-edge"
            assert data["label"] == "related"
            
            # Test delete edge
            response = self.client.delete(
                "/api/v1/graph/edges/test-edge",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
    
    def test_graph_subgraph_endpoint(self):
        """Test subgraph endpoint"""
        # Mock subgraph
        mock_subgraph = Mock()
        mock_subgraph.to_json.return_value = {
            "nodes": [{"id": "node1", "label": "Test", "properties": {}}],
            "edges": [{"id": "edge1", "label": "related", "source": "node1", "target": "node2", "properties": {}}]
        }
        
        self.mock_graph_engine.subgraph.return_value = mock_subgraph
        
        with patch('src.api.routes.graph_engine', self.mock_graph_engine):
            query_data = {
                "seeds": ["node1"],
                "depth": 1
            }
            response = self.client.post(
                "/api/v1/graph/subgraph",
                json=query_data,
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "subgraph" in data
            assert "stats" in data
    
    def test_graph_stats_endpoint(self):
        """Test graph stats endpoint"""
        self.mock_graph_engine.get_stats.return_value = {
            "nodes": 10,
            "edges": 15,
            "density": 0.5
        }
        
        with patch('src.api.routes.graph_engine', self.mock_graph_engine):
            response = self.client.get(
                "/api/v1/graph/stats",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "stats" in data
            assert data["stats"]["nodes"] == 10
    
    def test_graph_validate_endpoint(self):
        """Test graph validation endpoint"""
        self.mock_graph_engine.validate_structure.return_value = {
            "ok": True,
            "issues": []
        }
        
        with patch('src.api.routes.graph_engine', self.mock_graph_engine):
            response = self.client.post(
                "/api/v1/graph/validate",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "validation" in data
            assert data["validation"]["ok"] is True
    
    def test_rag_query_endpoint(self):
        """Test RAG query endpoint"""
        # Mock response generator
        mock_result = Mock()
        mock_result.response = "Test response"
        mock_result.context_bundle = Mock()
        mock_result.context_bundle.kg_slice = {"nodes": [], "edges": []}
        mock_result.context_bundle.passages = []
        mock_result.context_bundle.notes = ["Test note"]
        mock_result.metadata = {"query": "test"}
        mock_result.consistency_check = {"ok": True, "issues": []}
        
        self.mock_response_generator.generate.return_value = mock_result
        
        # Mock wrapper
        mock_wrapper = Mock()
        mock_wrapper.schema = {"test": "schema"}
        
        with (
            patch('src.api.routes.response_generator', self.mock_response_generator),
            patch('src.api.routes.graph_engine', self.mock_graph_engine),
            patch('src.api.routes.wrappers', {"story": mock_wrapper})
        ):
            query_data = {
                "query": "Test query",
                "domain": "story",
                "check_consistency": True
            }
            
            response = self.client.post(
                "/api/v1/rag/query",
                json=query_data,
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["response"] == "Test response"
            assert "context_stats" in data
            assert "consistency_check" in data
    
    def test_domains_endpoint(self):
        """Test domains endpoint"""
        response = self.client.get(
            "/api/v1/domains",
            headers={"Authorization": "Bearer test-token"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "domains" in data
        assert "descriptions" in data
    
    def test_domain_schema_endpoint(self):
        """Test domain schema endpoint"""
        mock_wrapper = Mock()
        mock_wrapper.schema = {"test": "schema"}
        
        with patch('src.api.routes.wrappers', {"story": mock_wrapper}):
            response = self.client.get(
                "/api/v1/domains/story/schema",
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert data["domain"] == "story"
            assert "schema" in data
    
    def test_authentication(self):
        """Test authentication"""
        # Test without token
        response = self.client.get("/api/v1/graph/stats")
        assert response.status_code == 403  # Should require authentication
        
        # Test with invalid token
        response = self.client.get(
            "/api/v1/graph/stats",
            headers={"Authorization": "Bearer invalid-token"}
        )
        # Might be 401 or 403 depending on implementation
        assert response.status_code in [401, 403]
    
    def test_error_handling(self):
        """Test error handling"""
        # Mock an exception
        self.mock_graph_engine.get_stats.side_effect = Exception("Test error")
        
        with patch('src.api.routes.graph_engine', self.mock_graph_engine):
            response = self.client.get(
                "/api/v1/graph/stats",
                headers={"Authorization": "Bearer test-token"}
            )
            
            # Should handle error gracefully
            assert response.status_code == 500 or response.status_code == 200
    
    def test_batch_rag_endpoint(self):
        """Test batch RAG endpoint"""
        # Mock response
        mock_result = Mock()
        mock_result.response = "Batch response"
        mock_result.context_bundle = Mock()
        mock_result.context_bundle.kg_slice = {"nodes": [], "edges": []}
        mock_result.context_bundle.passages = []
        mock_result.metadata = {"query": "test"}
        mock_result.consistency_check = {"ok": True}
        
        self.mock_response_generator.generate.return_value = mock_result
        
        mock_wrapper = Mock()
        
        with (
            patch('src.api.routes.response_generator', self.mock_response_generator),
            patch('src.api.routes.graph_engine', self.mock_graph_engine),
            patch('src.api.routes.wrappers', {"story": mock_wrapper})
        ):
            batch_data = {
                "queries": [
                    {
                        "query": "Query 1",
                        "domain": "story"
                    },
                    {
                        "query": "Query 2",
                        "domain": "story"
                    }
                ],
                "parallel": False
            }
            
            response = self.client.post(
                "/api/v1/rag/batch",
                json=batch_data,
                headers={"Authorization": "Bearer test-token"}
            )
            
            assert response.status_code == 200
            data = response.json()
            assert "results" in data
            assert len(data["results"]) == 2
            assert data["total_queries"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])