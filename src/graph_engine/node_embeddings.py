"""
Node Embeddings Module

Generate and manage embeddings for nodes.
"""

import logging
from typing import Dict, List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class NodeEmbeddings:
    """Generate and manage embeddings for graph nodes."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize node embeddings.
        
        Args:
            model_name: Name of the embedding model
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embeddings = {}

    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        return self.model.encode(text, convert_to_numpy=True)

    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors
        """
        return self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True)

    def embed_nodes(self, nodes: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for nodes.
        
        Args:
            nodes: Dictionary of node_id -> node_data
            
        Returns:
            Dictionary of node_id -> embedding
        """
        try:
            texts = []
            node_ids = []
            
            for node_id, node_data in nodes.items():
                # Combine node label and name for embedding
                text = f"{node_data.get('label', '')} {node_data.get('name', '')} {node_data.get('description', '')}"
                texts.append(text.strip())
                node_ids.append(node_id)
            
            embeddings = self.generate_embeddings_batch(texts)
            
            # Store embeddings
            for node_id, embedding in zip(node_ids, embeddings):
                self.embeddings[node_id] = embedding
            
            logger.info(f"Generated embeddings for {len(node_ids)} nodes")
            return {nid: emb for nid, emb in zip(node_ids, embeddings)}
            
        except Exception as e:
            logger.error(f"Error generating node embeddings: {e}")
            raise

    def get_embedding(self, node_id: str) -> Optional[np.ndarray]:
        """
        Get embedding for a node.
        
        Args:
            node_id: Node identifier
            
        Returns:
            Embedding vector or None
        """
        return self.embeddings.get(node_id)

    def save_embeddings(self, path: str) -> None:
        """
        Save embeddings to file.
        
        Args:
            path: Path to save embeddings
        """
        try:
            np.savez(path, **self.embeddings)
            logger.info(f"Embeddings saved to {path}")
        except Exception as e:
            logger.error(f"Error saving embeddings: {e}")
            raise

    def load_embeddings(self, path: str) -> None:
        """
        Load embeddings from file.
        
        Args:
            path: Path to load embeddings from
        """
        try:
            loaded = np.load(path, allow_pickle=True)
            self.embeddings = {key: loaded[key] for key in loaded.files}
            logger.info(f"Loaded {len(self.embeddings)} embeddings from {path}")
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            raise
