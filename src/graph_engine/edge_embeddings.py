"""
Edge Embeddings: Generate embeddings for graph edges
"""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import logging
from .graph_builder import GraphEngine, Edge, Node
from .node_embeddings import NodeEmbedder

logger = logging.getLogger(__name__)


class EdgeEmbedder:
    """
    Generate embeddings for graph edges
    """
    
    def __init__(self, node_embedder: Optional[NodeEmbedder] = None):
        """
        Initialize edge embedder
        
        Args:
            node_embedder: Optional node embedder for edge composition
        """
        self.node_embedder = node_embedder
        self.embedding_cache: Dict[str, np.ndarray] = {}
    
    def embed_edge(self, edge: Edge, source_node: Optional[Node] = None,
                  target_node: Optional[Node] = None, 
                  strategy: str = "concat") -> Optional[np.ndarray]:
        """
        Generate embedding for a single edge
        
        Args:
            edge: Edge object
            source_node: Optional source node object
            target_node: Optional target node object
            strategy: Embedding strategy ('concat', 'hadamard', 'average', 'weighted_l2')
            
        Returns:
            Edge embedding or None
        """
        if edge.id in self.embedding_cache:
            return self.embedding_cache[edge.id]
        
        # Get node embeddings if available
        source_embedding = None
        target_embedding = None
        
        if self.node_embedder and source_node:
            source_embedding = self.node_embedder.embed_node(source_node)
        if self.node_embedder and target_node:
            target_embedding = self.node_embedder.embed_node(target_node)
        
        # Generate edge embedding based on strategy
        if strategy == "concat" and source_embedding is not None and target_embedding is not None:
            # Concatenate source and target embeddings with edge label
            label_embedding = self._embed_label(edge.label)
            embedding = np.concatenate([
                source_embedding,
                target_embedding,
                label_embedding
            ])
        
        elif strategy == "hadamard" and source_embedding is not None and target_embedding is not None:
            # Hadamard product of source and target embeddings
            embedding = source_embedding * target_embedding
        
        elif strategy == "average" and source_embedding is not None and target_embedding is not None:
            # Average of source and target embeddings
            embedding = (source_embedding + target_embedding) / 2
        
        elif strategy == "weighted_l2" and source_embedding is not None and target_embedding is not None:
            # Weighted L2 distance
            diff = source_embedding - target_embedding
            embedding = diff * diff  # Element-wise square
        
        else:
            # Fallback: embed edge properties and label
            text_parts = [f"edge label: {edge.label}"]
            
            for key, value in edge.properties.items():
                if isinstance(value, str) and value.strip():
                    text_parts.append(f"{key}: {value}")
                elif isinstance(value, (int, float)):
                    text_parts.append(f"{key}: {value}")
            
            combined_text = " ".join(text_parts)
            
            # Use simple hash-based embedding
            from ..utils.embedding_utils import EmbeddingUtils
            embedding = EmbeddingUtils.hash_embedding(combined_text, dim=384)
        
        # Cache embedding
        self.embedding_cache[edge.id] = embedding
        
        return embedding
    
    def _embed_label(self, label: str) -> np.ndarray:
        """
        Generate embedding for edge label
        
        Args:
            label: Edge label
            
        Returns:
            Label embedding
        """
        from ..utils.embedding_utils import EmbeddingUtils
        return EmbeddingUtils.hash_embedding(f"edge_label: {label}", dim=128)
    
    def embed_graph_edges(self, graph: GraphEngine, 
                         strategy: str = "concat") -> Dict[str, np.ndarray]:
        """
        Generate embeddings for all edges in graph
        
        Args:
            graph: GraphEngine instance
            strategy: Embedding strategy
            
        Returns:
            Dictionary mapping edge ID to embedding
        """
        embeddings = {}
        
        for edge_id, edge in graph.edge_index.items():
            source_node = graph.node_index.get(edge.source)
            target_node = graph.node_index.get(edge.target)
            
            embedding = self.embed_edge(
                edge, source_node, target_node, strategy
            )
            
            if embedding is not None:
                embeddings[edge_id] = embedding
        
        logger.info(f"Generated embeddings for {len(embeddings)} edges")
        return embeddings
    
    def relational_embeddings(self, graph: GraphEngine, 
                            relation_types: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
        """
        Generate relation-specific embeddings
        
        Args:
            graph: GraphEngine instance
            relation_types: List of relation types to embed
            
        Returns:
            Dictionary mapping relation type to embedding
        """
        from collections import defaultdict
        import numpy as np
        
        # Group edges by label
        edges_by_label = defaultdict(list)
        
        for edge in graph.edge_index.values():
            if relation_types is None or edge.label in relation_types:
                edges_by_label[edge.label].append(edge)
        
        # Generate relation embeddings
        relation_embeddings = {}
        
        for label, edges in edges_by_label.items():
            # Collect all edge embeddings for this relation
            edge_embs = []
            
            for edge in edges[:100]:  # Limit for efficiency
                source_node = graph.node_index.get(edge.source)
                target_node = graph.node_index.get(edge.target)
                
                if source_node and target_node and self.node_embedder:
                    source_emb = self.node_embedder.embed_node(source_node)
                    target_emb = self.node_embedder.embed_node(target_node)
                    
                    if source_emb is not None and target_emb is not None:
                        # Relation as transformation from source to target
                        relation_emb = target_emb - source_emb
                        edge_embs.append(relation_emb)
            
            if edge_embs:
                # Average all relation embeddings for this label
                relation_embeddings[label] = np.mean(edge_embs, axis=0)
                logger.debug(f"Generated embedding for relation: {label}")
        
        return relation_embeddings
    
    def similarity_matrix(self, graph: GraphEngine, 
                         embeddings: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        Compute edge similarity matrix
        
        Args:
            graph: GraphEngine instance
            embeddings: Optional pre-computed edge embeddings
            
        Returns:
            Similarity matrix
        """
        if embeddings is None:
            embeddings = self.embed_graph_edges(graph)
        
        edge_ids = list(embeddings.keys())
        n_edges = len(edge_ids)
        
        if n_edges == 0:
            return np.array([])
        
        # Compute similarity matrix
        similarity = np.zeros((n_edges, n_edges))
        
        for i, edge_id_i in enumerate(edge_ids):
            emb_i = embeddings[edge_id_i]
            emb_i_norm = emb_i / (np.linalg.norm(emb_i) + 1e-8)
            
            for j, edge_id_j in enumerate(edge_ids):
                if i <= j:  # Compute upper triangle
                    emb_j = embeddings[edge_id_j]
                    emb_j_norm = emb_j / (np.linalg.norm(emb_j) + 1e-8)
                    
                    # Cosine similarity
                    sim = np.dot(emb_i_norm, emb_j_norm)
                    similarity[i, j] = sim
                    similarity[j, i] = sim
        
        return similarity
    
    def find_similar_edges(self, edge_id: str, graph: GraphEngine,
                          top_k: int = 5, threshold: float = 0.7) -> List[Tuple[str, float]]:
        """
        Find edges similar to a given edge
        
        Args:
            edge_id: Reference edge ID
            graph: GraphEngine instance
            top_k: Number of similar edges to return
            threshold: Similarity threshold
            
        Returns:
            List of (edge_id, similarity) tuples
        """
        if edge_id not in graph.edge_index:
            raise ValueError(f"Edge '{edge_id}' not found")
        
        # Get all edge embeddings
        embeddings = self.embed_graph_edges(graph)
        
        if edge_id not in embeddings:
            return []
        
        ref_embedding = embeddings[edge_id]
        ref_embedding_norm = ref_embedding / (np.linalg.norm(ref_embedding) + 1e-8)
        
        # Compute similarities
        similarities = []
        
        for other_id, other_emb in embeddings.items():
            if other_id == edge_id:
                continue
            
            other_emb_norm = other_emb / (np.linalg.norm(other_emb) + 1e-8)
            similarity = np.dot(ref_embedding_norm, other_emb_norm)
            
            if similarity >= threshold:
                similarities.append((other_id, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def save_embeddings(self, embeddings: Dict[str, np.ndarray], filepath: str) -> None:
        """
        Save edge embeddings to file
        
        Args:
            embeddings: Dictionary of embeddings
            filepath: Path to save embeddings
        """
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(embeddings, f)
        
        logger.info(f"Saved edge embeddings to {filepath}")
    
    def load_embeddings(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load edge embeddings from file
        
        Args:
            filepath: Path to embeddings file
            
        Returns:
            Dictionary of embeddings
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            embeddings = pickle.load(f)
        
        # Update cache
        self.embedding_cache.update(embeddings)
        
        logger.info(f"Loaded edge embeddings from {filepath}")
        return embeddings