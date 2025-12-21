"""
Node Embeddings: Generate embeddings for graph nodes
"""

from typing import Dict, List, Any, Optional, Union, Callable
import numpy as np
from sentence_transformers import SentenceTransformer
import logging
from ..utils.embedding_utils import EmbeddingUtils
from .graph_builder import GraphEngine, Node

logger = logging.getLogger(__name__)


class NodeEmbedder:
    """
    Generate embeddings for graph nodes
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        """
        Initialize node embedder
        
        Args:
            model_name: Sentence transformer model name
            device: Computation device (cpu/cuda)
        """
        self.model = None
        self.model_name = model_name
        self.device = device
        self.embedding_dim = 0
        self.embedding_cache: Dict[str, np.ndarray] = {}
        
        # Try to load model
        try:
            self.model = SentenceTransformer(model_name, device=device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"Loaded embedding model: {model_name} (dim={self.embedding_dim})")
        except Exception as e:
            logger.warning(f"Failed to load model {model_name}: {e}. Using fallback.")
    
    def embed_node(self, node: Node, strategy: str = "concat") -> Optional[np.ndarray]:
        """
        Generate embedding for a single node
        
        Args:
            node: Node object
            strategy: Embedding strategy ('concat', 'text_only', 'properties_only')
            
        Returns:
            Node embedding or None
        """
        if node.id in self.embedding_cache:
            return self.embedding_cache[node.id]
        
        # Prepare text for embedding
        texts = []
        
        if strategy in ["concat", "text_only"]:
            # Add label
            texts.append(f"label: {node.label}")
            
            # Add properties as text
            for key, value in node.properties.items():
                if isinstance(value, str) and value.strip():
                    texts.append(f"{key}: {value}")
                elif isinstance(value, (int, float)):
                    texts.append(f"{key}: {value}")
                elif isinstance(value, list):
                    texts.append(f"{key}: {' '.join(str(v) for v in value)}")
        
        if strategy in ["concat", "properties_only"]:
            # Use property values directly (for structured embedding)
            pass  # TODO: Implement structured property embedding
        
        if not texts:
            return None
        
        # Join texts
        combined_text = " ".join(texts)
        
        # Generate embedding
        if self.model:
            embedding = self.model.encode(combined_text)
        else:
            # Fallback: simple hash-based embedding
            embedding = EmbeddingUtils.hash_embedding(combined_text, dim=self.embedding_dim or 384)
        
        # Cache embedding
        self.embedding_cache[node.id] = embedding
        
        return embedding
    
    def embed_graph(self, graph: GraphEngine, batch_size: int = 32) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for all nodes in graph
        
        Args:
            graph: GraphEngine instance
            batch_size: Batch size for embedding generation
            
        Returns:
            Dictionary mapping node ID to embedding
        """
        embeddings = {}
        
        # Prepare texts for batch processing
        node_ids = []
        texts = []
        
        for node_id, node in graph.node_index.items():
            # Skip if already cached
            if node_id in self.embedding_cache:
                embeddings[node_id] = self.embedding_cache[node_id]
                continue
            
            # Prepare text
            text_parts = [f"label: {node.label}"]
            for key, value in node.properties.items():
                if isinstance(value, str) and value.strip():
                    text_parts.append(f"{key}: {value}")
                elif isinstance(value, (int, float)):
                    text_parts.append(f"{key}: {value}")
            
            combined_text = " ".join(text_parts)
            node_ids.append(node_id)
            texts.append(combined_text)
        
        # Generate embeddings in batches
        if self.model and texts:
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                batch_ids = node_ids[i:i+batch_size]
                
                batch_embeddings = self.model.encode(batch_texts)
                
                for node_id, embedding in zip(batch_ids, batch_embeddings):
                    embeddings[node_id] = embedding
                    self.embedding_cache[node_id] = embedding
                
                logger.debug(f"Embedded batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
        
        elif texts:  # Fallback
            for node_id, text in zip(node_ids, texts):
                embedding = EmbeddingUtils.hash_embedding(text, dim=self.embedding_dim or 384)
                embeddings[node_id] = embedding
                self.embedding_cache[node_id] = embedding
        
        logger.info(f"Generated embeddings for {len(embeddings)} nodes")
        return embeddings
    
    def structural_embeddings(self, graph: GraphEngine, method: str = "node2vec", 
                             dimensions: int = 128, **kwargs) -> Dict[str, np.ndarray]:
        """
        Generate structural embeddings based on graph topology
        
        Args:
            graph: GraphEngine instance
            method: Structural embedding method ('node2vec', 'deepwalk', 'graphsage')
            dimensions: Embedding dimensions
            **kwargs: Additional parameters for embedding method
            
        Returns:
            Dictionary mapping node ID to structural embedding
        """
        try:
            if method == "node2vec":
                return self._node2vec_embeddings(graph, dimensions, **kwargs)
            elif method == "deepwalk":
                return self._deepwalk_embeddings(graph, dimensions, **kwargs)
            elif method == "graphsage":
                return self._graphsage_embeddings(graph, dimensions, **kwargs)
            else:
                raise ValueError(f"Unknown structural embedding method: {method}")
        except ImportError as e:
            logger.error(f"Failed to generate structural embeddings: {e}")
            return {}
    
    def _node2vec_embeddings(self, graph: GraphEngine, dimensions: int = 128, 
                            walk_length: int = 80, num_walks: int = 10,
                            window_size: int = 10, workers: int = 4) -> Dict[str, np.ndarray]:
        """
        Generate Node2Vec embeddings
        """
        try:
            from node2vec import Node2Vec
            
            # Convert to NetworkX graph
            import networkx as nx
            nx_graph = nx.Graph(graph.graph.to_undirected())
            
            # Initialize Node2Vec
            node2vec = Node2Vec(
                nx_graph,
                dimensions=dimensions,
                walk_length=walk_length,
                num_walks=num_walks,
                workers=workers
            )
            
            # Train model
            model = node2vec.fit(window=window_size, min_count=1, batch_words=4)
            
            # Get embeddings
            embeddings = {}
            for node_id in graph.node_index.keys():
                if str(node_id) in model.wv:
                    embeddings[node_id] = model.wv[str(node_id)]
                else:
                    # Fallback: zero vector
                    embeddings[node_id] = np.zeros(dimensions)
            
            return embeddings
            
        except ImportError:
            logger.error("node2vec package not installed. Install with: pip install node2vec")
            return {}
    
    def _deepwalk_embeddings(self, graph: GraphEngine, dimensions: int = 128,
                            walk_length: int = 80, num_walks: int = 10,
                            window_size: int = 10) -> Dict[str, np.ndarray]:
        """
        Generate DeepWalk embeddings (simplified version)
        """
        # Simplified implementation - in practice, use a proper DeepWalk library
        embeddings = {}
        
        # Simple random walk based embedding
        import networkx as nx
        nx_graph = nx.Graph(graph.graph.to_undirected())
        
        # Initialize random embeddings
        np.random.seed(42)
        for node_id in graph.node_index.keys():
            embeddings[node_id] = np.random.randn(dimensions)
        
        # Simple random walk update (very simplified)
        for node_id in graph.node_index.keys():
            # Perform random walks
            for _ in range(num_walks):
                current = str(node_id)
                walk = [current]
                
                for _ in range(walk_length - 1):
                    neighbors = list(nx_graph.neighbors(current))
                    if not neighbors:
                        break
                    current = np.random.choice(neighbors)
                    walk.append(current)
                
                # Update embeddings (simplified)
                if len(walk) > 1:
                    for i in range(len(walk)):
                        for j in range(max(0, i-window_size), min(len(walk), i+window_size)):
                            if i != j and walk[i] in embeddings and walk[j] in embeddings:
                                # Simple update
                                diff = embeddings[walk[i]] - embeddings[walk[j]]
                                embeddings[walk[i]] -= 0.01 * diff
                                embeddings[walk[j]] += 0.01 * diff
        
        return embeddings
    
    def _graphsage_embeddings(self, graph: GraphEngine, dimensions: int = 256, 
                             num_layers: int = 2, hidden_channels: int = 256) -> Dict[str, np.ndarray]:
        """
        Generate GraphSAGE embeddings
        """
        try:
            import torch
            from torch_geometric.nn import SAGEConv
            from torch_geometric.data import Data
            
            # Convert to PyTorch Geometric format
            edge_index = []
            node_mapping = {node_id: i for i, node_id in enumerate(graph.node_index.keys())}
            
            for edge in graph.edge_index.values():
                if edge.source in node_mapping and edge.target in node_mapping:
                    edge_index.append([node_mapping[edge.source], node_mapping[edge.target]])
            
            if not edge_index:
                logger.warning("No edges found for GraphSAGE")
                return {}
            
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            
            # Create node features (use semantic embeddings if available)
            node_features = []
            for node_id in graph.node_index.keys():
                if node_id in self.embedding_cache:
                    node_features.append(self.embedding_cache[node_id])
                else:
                    # Use one-hot encoding based on label
                    node = graph.node_index[node_id]
                    # Simple feature based on label hash
                    import hashlib
                    label_hash = int(hashlib.md5(node.label.encode()).hexdigest()[:8], 16)
                    feature = np.zeros(16)
                    feature[label_hash % 16] = 1
                    node_features.append(feature)
            
            x = torch.tensor(np.array(node_features), dtype=torch.float)
            
            # Create data object
            data = Data(x=x, edge_index=edge_index)
            
            # Define GraphSAGE model
            class GraphSAGE(torch.nn.Module):
                def __init__(self, in_channels, hidden_channels, out_channels, num_layers):
                    super().__init__()
                    self.convs = torch.nn.ModuleList()
                    
                    self.convs.append(SAGEConv(in_channels, hidden_channels))
                    for _ in range(num_layers - 2):
                        self.convs.append(SAGEConv(hidden_channels, hidden_channels))
                    self.convs.append(SAGEConv(hidden_channels, out_channels))
                    
                    self.dropout = 0.5
                
                def forward(self, x, edge_index):
                    for conv in self.convs[:-1]:
                        x = conv(x, edge_index)
                        x = torch.relu(x)
                        x = torch.dropout(x, p=self.dropout, train=self.training)
                    x = self.convs[-1](x, edge_index)
                    return x
            
            # Train model
            model = GraphSAGE(
                in_channels=x.size(1),
                hidden_channels=hidden_channels,
                out_channels=dimensions,
                num_layers=num_layers
            )
            
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            
            model.train()
            for epoch in range(100):
                optimizer.zero_grad()
                out = model(data.x, data.edge_index)
                
                # Simple reconstruction loss
                loss = torch.mean(out ** 2)
                loss.backward()
                optimizer.step()
                
                if epoch % 20 == 0:
                    logger.debug(f"GraphSAGE epoch {epoch}, loss: {loss.item():.4f}")
            
            # Get embeddings
            model.eval()
            with torch.no_grad():
                embeddings_tensor = model(data.x, data.edge_index)
                embeddings_np = embeddings_tensor.numpy()
            
            # Map back to node IDs
            embeddings = {}
            for i, node_id in enumerate(graph.node_index.keys()):
                embeddings[node_id] = embeddings_np[i]
            
            return embeddings
            
        except ImportError as e:
            logger.error(f"PyTorch Geometric not installed: {e}")
            return {}
    
    def hybrid_embeddings(self, graph: GraphEngine, semantic_weight: float = 0.7,
                         structural_weight: float = 0.3, structural_method: str = "node2vec") -> Dict[str, np.ndarray]:
        """
        Generate hybrid embeddings combining semantic and structural information
        
        Args:
            graph: GraphEngine instance
            semantic_weight: Weight for semantic embeddings
            structural_weight: Weight for structural embeddings
            structural_method: Method for structural embeddings
            
        Returns:
            Dictionary mapping node ID to hybrid embedding
        """
        # Get semantic embeddings
        semantic_embs = self.embed_graph(graph)
        
        # Get structural embeddings
        structural_embs = self.structural_embeddings(graph, method=structural_method)
        
        if not semantic_embs or not structural_embs:
            logger.warning("Could not generate both embedding types, returning available embeddings")
            return semantic_embs or structural_embs
        
        # Combine embeddings
        hybrid_embs = {}
        
        for node_id in graph.node_index.keys():
            if node_id in semantic_embs and node_id in structural_embs:
                sem_emb = semantic_embs[node_id]
                struct_emb = structural_embs[node_id]
                
                # Normalize embeddings
                sem_emb_norm = sem_emb / (np.linalg.norm(sem_emb) + 1e-8)
                struct_emb_norm = struct_emb / (np.linalg.norm(struct_emb) + 1e-8)
                
                # Combine
                hybrid = (semantic_weight * sem_emb_norm + 
                         structural_weight * struct_emb_norm)
                hybrid_embs[node_id] = hybrid
            elif node_id in semantic_embs:
                hybrid_embs[node_id] = semantic_embs[node_id]
            elif node_id in structural_embs:
                hybrid_embs[node_id] = structural_embs[node_id]
        
        logger.info(f"Generated hybrid embeddings for {len(hybrid_embs)} nodes")
        return hybrid_embs
    
    def save_embeddings(self, embeddings: Dict[str, np.ndarray], filepath: str) -> None:
        """
        Save embeddings to file
        
        Args:
            embeddings: Dictionary of embeddings
            filepath: Path to save embeddings
        """
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(embeddings, f)
        
        logger.info(f"Saved embeddings to {filepath}")
    
    def load_embeddings(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load embeddings from file
        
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
        
        logger.info(f"Loaded embeddings from {filepath}")
        return embeddings