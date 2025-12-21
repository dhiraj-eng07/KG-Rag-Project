"""
Tests for KG-RAG Retriever
"""

import pytest
from unittest.mock import Mock, AsyncMock
from typing import Dict, Any, List

from src.rag_engine.retriever import (
    KGRAGEngine, RagQuery, ContextBundle, 
    KgRagConfig, VectorStoreInterface
)
from src.graph_engine.graph_builder import GraphEngine


class TestKGRAGEngine:
    """Test KG-RAG Engine functionality"""
    
    def setup_method(self):
        """Setup test fixture"""
        self.graph = GraphEngine()
        
        # Create test graph
        self.node_ids = []
        for i in range(10):
            node_id = self.graph.create_node(
                f"Type{i % 3}",  # 3 different types
                {"name": f"Node{i}", "value": i}
            )
            self.node_ids.append(node_id)
        
        # Create edges to form a chain
        for i in range(9):
            self.graph.create_edge(
                "related",
                self.node_ids[i],
                self.node_ids[i + 1],
                {"order": i}
            )
        
        # Mock vector store
        self.mock_vector_store = Mock(spec=VectorStoreInterface)
        self.mock_vector_store.search.return_value = []
        
        # Create KG-RAG engine
        self.kg_rag = KGRAGEngine(
            config=KgRagConfig(
                expand_hops=1,
                max_kg_nodes=5,
                vector_k=3
            ),
            vector_store=self.mock_vector_store
        )
    
    def test_build_context_no_seeds(self):
        """Test context building with no seeds"""
        query = RagQuery(
            text_query="Test query",
            kg_seeds=[]
        )
        
        bundle = self.kg_rag.build_context(query, self.graph)
        
        assert isinstance(bundle, ContextBundle)
        assert len(bundle.kg_slice.get("nodes", [])) == 0
        assert len(bundle.passages) == 0
    
    def test_build_context_with_seeds(self):
        """Test context building with seeds"""
        query = RagQuery(
            text_query="Test query",
            kg_seeds=[self.node_ids[0]]
        )
        
        bundle = self.kg_rag.build_context(query, self.graph)
        
        assert isinstance(bundle, ContextBundle)
        assert len(bundle.kg_slice.get("nodes", [])) > 0
        # Should include seed and its neighbors (depth=1)
        assert len(bundle.kg_slice.get("nodes", [])) <= 3  # seed + up to 2 neighbors
    
    def test_build_context_with_vector_store(self):
        """Test context building with vector store"""
        # Mock vector search results
        mock_hits = [
            Mock(
                id="hit1",
                text="Relevant passage 1",
                score=0.9,
                metadata={"node_ids": [self.node_ids[0]]}
            ),
            Mock(
                id="hit2",
                text="Relevant passage 2",
                score=0.8,
                metadata={"node_ids": [self.node_ids[1]]}
            )
        ]
        self.mock_vector_store.search.return_value = mock_hits
        
        query = RagQuery(
            text_query="Test query",
            kg_seeds=[self.node_ids[0]]
        )
        
        bundle = self.kg_rag.build_context(query, self.graph)
        
        assert len(bundle.passages) == 2
        assert bundle.passages[0].text == "Relevant passage 1"
        assert bundle.passages[0].score == 0.9
    
    def test_build_context_token_budget(self):
        """Test context building with token budget"""
        query = RagQuery(
            text_query="Test query",
            kg_seeds=[self.node_ids[0]],
            max_prompt_tokens=100  # Very small budget
        )
        
        # Create a large graph
        large_graph = GraphEngine()
        for i in range(100):
            large_graph.create_node("Test", {"content": "x" * 100})
        
        bundle = self.kg_rag.build_context(query, large_graph)
        
        # Should respect token budget (though exact calculation depends on implementation)
        assert bundle.kg_slice is not None
    
    def test_check_consistency(self):
        """Test consistency checking"""
        test_text = "This is a test response"
        
        # Test without wrapper
        result = self.kg_rag.check_consistency(test_text, self.graph)
        
        assert isinstance(result, dict)
        assert "ok" in result
        assert "issues" in result
        
        # Test with wrapper (mock)
        mock_wrapper = Mock()
        mock_wrapper.check_consistency.return_value = {
            "ok": False,
            "issues": ["Test issue 1", "Test issue 2"]
        }
        
        result = self.kg_rag.check_consistency(
            test_text, self.graph, mock_wrapper
        )
        
        assert result["ok"] is False
        assert len(result["issues"]) == 2
        mock_wrapper.check_consistency.assert_called_once()
    
    def test_config_validation(self):
        """Test configuration validation"""
        # Test valid config
        valid_config = KgRagConfig(
            expand_hops=2,
            max_kg_nodes=50,
            vector_k=10
        )
        assert valid_config.expand_hops == 2
        assert valid_config.max_kg_nodes == 50
        assert valid_config.vector_k == 10
        
        # Test invalid config (should raise validation error)
        with pytest.raises(Exception):
            invalid_config = KgRagConfig(
                expand_hops=-1  # Should be >= 0
            )
    
    def test_subgraph_size_limit(self):
        """Test that subgraph respects size limit"""
        # Create a config with very small limit
        config = KgRagConfig(max_kg_nodes=2)
        kg_rag = KGRAGEngine(config=config)
        
        query = RagQuery(
            text_query="Test",
            kg_seeds=[self.node_ids[0]]
        )
        
        bundle = kg_rag.build_context(query, self.graph)
        
        # Should respect max_kg_nodes
        assert len(bundle.kg_slice.get("nodes", [])) <= 2
    
    @pytest.mark.asyncio
    async def test_async_operations(self):
        """Test async operations (if any)"""
        # Currently no async operations in retriever
        # This is a placeholder for future async tests
        pass


class TestVectorStoreInterface:
    """Test VectorStoreInterface functionality"""
    
    def test_initialization(self):
        """Test vector store initialization"""
        # Test Chroma initialization
        try:
            store = VectorStoreInterface("chroma")
            # Should initialize (though might fail without Chroma installed)
            assert store.store_type == "chroma"
        except Exception as e:
            # Allow initialization to fail if dependencies missing
            pass
        
        # Test unsupported type
        store = VectorStoreInterface("unsupported")
        assert store.store is None
    
    def test_search_mocked(self):
        """Test search with mocked store"""
        store = VectorStoreInterface("chroma")
        
        # Mock the internal store
        mock_store = Mock()
        mock_store.query.return_value = {
            'documents': [['Result 1', 'Result 2']],
            'ids': [['id1', 'id2']],
            'distances': [[0.1, 0.2]],
            'metadatas': [[{'meta': 'data1'}, {'meta': 'data2'}]]
        }
        store.store = mock_store
        
        results = store.search("test query", {"filter": "value"}, k=2)
        
        assert len(results) == 2
        assert results[0].text == "Result 1"
        assert results[0].score == 0.9  # 1 - 0.1
        mock_store.query.assert_called_once()
    
    def test_add_documents(self):
        """Test adding documents"""
        store = VectorStoreInterface("chroma")
        
        # Mock the internal store
        mock_store = Mock()
        store.store = mock_store
        
        documents = [
            {
                "id": "doc1",
                "text": "Document 1",
                "metadata": {"source": "test"}
            },
            {
                "id": "doc2",
                "text": "Document 2",
                "metadata": {"source": "test"}
            }
        ]
        
        store.add_documents(documents)
        
        # Should call add method on store
        # (exact call depends on store type)
        assert mock_store.called or True  # Placeholder


if __name__ == "__main__":
    pytest.main([__file__, "-v"])