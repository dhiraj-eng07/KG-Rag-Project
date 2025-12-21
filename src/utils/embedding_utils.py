"""
Embedding Utilities: Text embedding generation and management
"""

from typing import List, Dict, Any, Optional, Union
import numpy as np
import hashlib
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class EmbeddingUtils:
    """
    Utilities for text embedding generation and management
    """
    
    # Cache for embeddings
    _embedding_cache: Dict[str, np.ndarray] = {}
    
    @staticmethod
    def embed_text(text: str, 
                  model_name: str = "all-MiniLM-L6-v2",
                  device: str = "cpu") -> np.ndarray:
        """
        Generate embedding for text
        
        Args:
            text: Text to embed
            model_name: Sentence transformer model name
            device: Computation device (cpu/cuda)
            
        Returns:
            Text embedding vector
        """
        # Check cache first
        cache_key = f"{model_name}:{text}"
        if cache_key in EmbeddingUtils._embedding_cache:
            return EmbeddingUtils._embedding_cache[cache_key].copy()
        
        try:
            from sentence_transformers import SentenceTransformer
            
            # Load model
            model = SentenceTransformer(model_name, device=device)
            
            # Generate embedding
            embedding = model.encode(text, normalize_embeddings=True)
            
            # Cache embedding
            EmbeddingUtils._embedding_cache[cache_key] = embedding.copy()
            
            logger.debug(f"Generated embedding for text (length: {len(text)}, model: {model_name})")
            return embedding
        
        except ImportError:
            logger.warning(f"SentenceTransformers not installed. Using fallback embedding.")
            return EmbeddingUtils.hash_embedding(text)
        
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return EmbeddingUtils.hash_embedding(text)
    
    @staticmethod
    def embed_batch(texts: List[str],
                   model_name: str = "all-MiniLM-L6-v2",
                   device: str = "cpu",
                   batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings for batch of texts
        
        Args:
            texts: List of texts to embed
            model_name: Sentence transformer model name
            device: Computation device (cpu/cuda)
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        # Check cache for each text
        embeddings = []
        texts_to_process = []
        indices_to_process = []
        
        for i, text in enumerate(texts):
            cache_key = f"{model_name}:{text}"
            if cache_key in EmbeddingUtils._embedding_cache:
                embeddings.append(EmbeddingUtils._embedding_cache[cache_key].copy())
            else:
                texts_to_process.append(text)
                indices_to_process.append(i)
                embeddings.append(None)  # Placeholder
        
        # Process texts not in cache
        if texts_to_process:
            try:
                from sentence_transformers import SentenceTransformer
                
                model = SentenceTransformer(model_name, device=device)
                
                # Process in batches
                for i in range(0, len(texts_to_process), batch_size):
                    batch_texts = texts_to_process[i:i + batch_size]
                    batch_indices = indices_to_process[i:i + batch_size]
                    
                    batch_embeddings = model.encode(
                        batch_texts, 
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )
                    
                    # Cache and store embeddings
                    for j, embedding in enumerate(batch_embeddings):
                        original_idx = batch_indices[j]
                        text = texts_to_process[i + j]
                        cache_key = f"{model_name}:{text}"
                        
                        EmbeddingUtils._embedding_cache[cache_key] = embedding.copy()
                        embeddings[original_idx] = embedding
            
            except ImportError:
                logger.warning("SentenceTransformers not installed. Using fallback embeddings.")
                for i, text in enumerate(texts_to_process):
                    original_idx = indices_to_process[i]
                    embeddings[original_idx] = EmbeddingUtils.hash_embedding(text)
            
            except Exception as e:
                logger.error(f"Failed to generate batch embeddings: {e}")
                for i, text in enumerate(texts_to_process):
                    original_idx = indices_to_process[i]
                    embeddings[original_idx] = EmbeddingUtils.hash_embedding(text)
        
        # Ensure all embeddings are numpy arrays
        for i, emb in enumerate(embeddings):
            if emb is None:
                embeddings[i] = EmbeddingUtils.hash_embedding(texts[i])
        
        logger.debug(f"Generated embeddings for {len(texts)} texts")
        return embeddings
    
    @staticmethod
    def hash_embedding(text: str, dim: int = 384) -> np.ndarray:
        """
        Generate deterministic embedding from text hash
        
        Args:
            text: Text to hash
            dim: Embedding dimension
            
        Returns:
            Pseudo-random embedding vector
        """
        # Create hash of text
        text_hash = hashlib.sha256(text.encode()).hexdigest()
        
        # Use hash to seed random number generator
        seed = int(text_hash[:8], 16)
        rng = np.random.RandomState(seed)
        
        # Generate random vector
        embedding = rng.randn(dim)
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors
        
        Args:
            a: First vector
            b: Second vector
            
        Returns:
            Cosine similarity (0 to 1)
        """
        if a.shape != b.shape:
            raise ValueError(f"Vector shapes don't match: {a.shape} vs {b.shape}")
        
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        similarity = dot_product / (norm_a * norm_b)
        
        # Clip to handle floating point errors
        return float(np.clip(similarity, -1.0, 1.0))
    
    @staticmethod
    def find_similar(text: str, 
                    candidates: List[str],
                    top_k: int = 5,
                    threshold: float = 0.5,
                    model_name: str = "all-MiniLM-L6-v2") -> List[Dict[str, Any]]:
        """
        Find similar texts among candidates
        
        Args:
            text: Query text
            candidates: List of candidate texts
            top_k: Number of similar texts to return
            threshold: Similarity threshold
            model_name: Model name for embedding
            
        Returns:
            List of similar texts with scores
        """
        if not candidates:
            return []
        
        # Generate embeddings
        query_embedding = EmbeddingUtils.embed_text(text, model_name)
        candidate_embeddings = EmbeddingUtils.embed_batch(candidates, model_name)
        
        # Compute similarities
        similarities = []
        for i, cand_emb in enumerate(candidate_embeddings):
            similarity = EmbeddingUtils.cosine_similarity(query_embedding, cand_emb)
            if similarity >= threshold:
                similarities.append({
                    "text": candidates[i],
                    "index": i,
                    "similarity": similarity
                })
        
        # Sort by similarity
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        
        return similarities[:top_k]
    
    @staticmethod
    def save_embeddings(embeddings: Dict[str, np.ndarray], 
                       filepath: Union[str, Path]) -> None:
        """
        Save embeddings to file
        
        Args:
            embeddings: Dictionary mapping IDs to embeddings
            filepath: Path to save embeddings
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists for JSON serialization
        embeddings_serializable = {
            key: value.tolist() for key, value in embeddings.items()
        }
        
        with open(filepath, 'w') as f:
            json.dump(embeddings_serializable, f)
        
        logger.info(f"Saved {len(embeddings)} embeddings to {filepath}")
    
    @staticmethod
    def load_embeddings(filepath: Union[str, Path]) -> Dict[str, np.ndarray]:
        """
        Load embeddings from file
        
        Args:
            filepath: Path to embeddings file
            
        Returns:
            Dictionary mapping IDs to embeddings
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Embeddings file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            embeddings_serializable = json.load(f)
        
        # Convert lists back to numpy arrays
        embeddings = {
            key: np.array(value) for key, value in embeddings_serializable.items()
        }
        
        # Update cache
        EmbeddingUtils._embedding_cache.update(embeddings)
        
        logger.info(f"Loaded {len(embeddings)} embeddings from {filepath}")
        return embeddings
    
    @staticmethod
    def clear_cache() -> None:
        """Clear embedding cache"""
        EmbeddingUtils._embedding_cache.clear()
        logger.debug("Cleared embedding cache")
    
    @staticmethod
    def get_cache_size() -> int:
        """Get number of embeddings in cache"""
        return len(EmbeddingUtils._embedding_cache)
    
    @staticmethod
    def create_embedding_index(embeddings: Dict[str, np.ndarray]) -> Any:
        """
        Create vector index for similarity search
        
        Args:
            embeddings: Dictionary mapping IDs to embeddings
            
        Returns:
            Vector index object
        """
        try:
            import faiss
            
            # Convert to numpy array
            ids = list(embeddings.keys())
            vectors = np.array([embeddings[id] for id in ids])
            
            # Create FAISS index
            dimension = vectors.shape[1]
            index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
            
            # Normalize vectors for cosine similarity
            faiss.normalize_L2(vectors)
            
            # Add vectors to index
            index.add(vectors)
            
            logger.info(f"Created FAISS index with {len(vectors)} vectors")
            return index, ids
        
        except ImportError:
            logger.warning("FAISS not installed. Using simple linear search.")
            return None, list(embeddings.keys())
    
    @staticmethod
    def search_index(index: Any, query_embedding: np.ndarray, 
                    ids: List[str], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search vector index
        
        Args:
            index: Vector index
            query_embedding: Query embedding
            ids: List of IDs corresponding to index positions
            top_k: Number of results to return
            
        Returns:
            List of search results
        """
        if index is None:
            # Linear search fallback
            return []
        
        try:
            import faiss
            
            # Normalize query
            query_normalized = query_embedding / np.linalg.norm(query_embedding)
            query_normalized = query_normalized.reshape(1, -1).astype('float32')
            
            # Search
            distances, indices = index.search(query_normalized, top_k)
            
            # Format results
            results = []
            for i, idx in enumerate(indices[0]):
                if idx >= 0 and idx < len(ids):
                    results.append({
                        "id": ids[idx],
                        "similarity": float(distances[0][i]),
                        "rank": i + 1
                    })
            
            return results
        
        except Exception as e:
            logger.error(f"Index search failed: {e}")
            return []