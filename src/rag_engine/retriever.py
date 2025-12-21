"""
KG-RAG Retriever: Hybrid retrieval combining KG and vector search
"""

from typing import Dict, List, Any, Optional, Tuple
import json
import logging
from dataclasses import dataclass
from pydantic import BaseModel, Field
from ..graph_engine.graph_builder import GraphEngine
from ..utils.embedding_utils import EmbeddingUtils

logger = logging.getLogger(__name__)


@dataclass
class RagQuery:
    """RAG query structure"""
    text_query: str
    kg_seeds: Optional[List[str]] = None
    scope: Optional[Dict[str, Any]] = None
    max_prompt_tokens: Optional[int] = None


@dataclass
class VectorHit:
    """Vector search result"""
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


@dataclass
class ContextBundle:
    """Retrieved context bundle"""
    kg_slice: Any  # GraphSnapshot
    passages: List[VectorHit]
    notes: List[str] = None
    
    def __post_init__(self):
        if self.notes is None:
            self.notes = []


class KgRagConfig(BaseModel):
    """KG-RAG configuration"""
    expand_hops: int = Field(default=1, ge=0, le=5)
    allowed_edge_labels: Optional[List[str]] = None
    max_kg_nodes: int = Field(default=60, ge=1, le=1000)
    vector_k: int = Field(default=8, ge=1, le=100)
    route_by_metadata: bool = True
    max_prompt_tokens: int = Field(default=4000, ge=100, le=32000)


class VectorStoreInterface:
    """Interface for vector stores"""
    
    def __init__(self, store_type: str = "chroma", **kwargs):
        self.store_type = store_type
        self.store = None
        self._initialize_store(**kwargs)
    
    def _initialize_store(self, **kwargs):
        """Initialize vector store"""
        if self.store_type == "chroma":
            try:
                import chromadb
                from chromadb.config import Settings
                
                persist_directory = kwargs.get("persist_directory", "./data/vector_store")
                collection_name = kwargs.get("collection_name", "kg_rag_embeddings")
                
                client = chromadb.PersistentClient(
                    path=persist_directory,
                    settings=Settings(anonymized_telemetry=False)
                )
                
                self.store = client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                
                logger.info(f"Initialized Chroma vector store at {persist_directory}")
                
            except ImportError:
                logger.error("ChromaDB not installed. Install with: pip install chromadb")
                self.store = None
        
        elif self.store_type == "qdrant":
            try:
                from qdrant_client import QdrantClient
                from qdrant_client.models import Distance, VectorParams
                
                host = kwargs.get("host", "localhost")
                port = kwargs.get("port", 6333)
                collection_name = kwargs.get("collection_name", "kg_rag_embeddings")
                
                self.store = QdrantClient(host=host, port=port)
                
                # Ensure collection exists
                try:
                    self.store.get_collection(collection_name)
                except:
                    self.store.create_collection(
                        collection_name=collection_name,
                        vectors_config=VectorParams(
                            size=kwargs.get("embedding_dim", 384),
                            distance=Distance.COSINE
                        )
                    )
                
                logger.info(f"Initialized Qdrant vector store at {host}:{port}")
                
            except ImportError:
                logger.error("Qdrant client not installed. Install with: pip install qdrant-client")
                self.store = None
        
        else:
            logger.warning(f"Unsupported vector store type: {self.store_type}")
            self.store = None
    
    def search(self, query: str, filter: Optional[Dict[str, Any]] = None, 
               k: int = 10) -> List[VectorHit]:
        """
        Search vector store
        
        Args:
            query: Text query
            filter: Metadata filter
            k: Number of results
            
        Returns:
            List of vector hits
        """
        if not self.store:
            logger.warning("Vector store not initialized")
            return []
        
        try:
            # Generate query embedding
            embedding = EmbeddingUtils.embed_text(query)
            
            if self.store_type == "chroma":
                results = self.store.query(
                    query_embeddings=[embedding.tolist()],
                    n_results=k,
                    where=filter
                )
                
                hits = []
                if results['documents']:
                    for i, doc in enumerate(results['documents'][0]):
                        hits.append(VectorHit(
                            id=results['ids'][0][i],
                            text=doc,
                            score=1.0 - results['distances'][0][i],  # Chroma returns distances
                            metadata=results['metadatas'][0][i] if results['metadatas'] else {}
                        ))
                return hits
            
            elif self.store_type == "qdrant":
                from qdrant_client.models import Filter, FieldCondition, MatchValue
                
                # Build filter
                qdrant_filter = None
                if filter:
                    conditions = []
                    for key, value in filter.items():
                        conditions.append(
                            FieldCondition(key=f"metadata.{key}", match=MatchValue(value=value))
                        )
                    qdrant_filter = Filter(must=conditions)
                
                results = self.store.search(
                    collection_name="kg_rag_embeddings",
                    query_vector=embedding.tolist(),
                    query_filter=qdrant_filter,
                    limit=k
                )
                
                hits = []
                for result in results:
                    hits.append(VectorHit(
                        id=str(result.id),
                        text=result.payload.get("text", ""),
                        score=result.score,
                        metadata=result.payload.get("metadata", {})
                    ))
                return hits
        
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Add documents to vector store
        
        Args:
            documents: List of documents with text and metadata
        """
        if not self.store:
            logger.warning("Vector store not initialized")
            return
        
        try:
            texts = [doc["text"] for doc in documents]
            metadatas = [doc.get("metadata", {}) for doc in documents]
            ids = [doc.get("id", f"doc_{i}") for i, doc in enumerate(documents)]
            
            # Generate embeddings
            embeddings = [EmbeddingUtils.embed_text(text).tolist() for text in texts]
            
            if self.store_type == "chroma":
                self.store.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )
            
            elif self.store_type == "qdrant":
                from qdrant_client.models import PointStruct
                
                points = [
                    PointStruct(
                        id=idx,
                        vector=emb,
                        payload={"text": text, "metadata": meta}
                    )
                    for idx, (emb, text, meta) in enumerate(zip(embeddings, texts, metadatas))
                ]
                
                self.store.upsert(
                    collection_name="kg_rag_embeddings",
                    points=points
                )
            
            logger.info(f"Added {len(documents)} documents to vector store")
        
        except Exception as e:
            logger.error(f"Failed to add documents to vector store: {e}")


class KGRAGEngine:
    """
    KG-RAG Engine: Hybrid retrieval with KG-based query expansion
    """
    
    def __init__(self, config: Optional[KgRagConfig] = None, 
                 vector_store: Optional[VectorStoreInterface] = None):
        self.config = config or KgRagConfig()
        self.vector_store = vector_store
        logger.info("KG-RAG Engine initialized")
    
    def build_context(self, query: RagQuery, graph: GraphEngine,
                     wrapper: Optional[Any] = None) -> ContextBundle:
        """
        Build context bundle for RAG
        
        Args:
            query: RAG query
            graph: GraphEngine instance
            wrapper: Optional domain wrapper
            
        Returns:
            ContextBundle with KG slice and vector passages
        """
        notes = []
        
        # Step 1: Expand seeds using KG
        expanded_seeds = self._expand_seeds(query, graph, wrapper, notes)
        
        # Step 2: Extract KG slice
        kg_slice = self._extract_kg_slice(expanded_seeds, graph, notes)
        
        # Step 3: Build metadata filter
        metadata_filter = self._build_metadata_filter(kg_slice, wrapper, query.scope)
        
        # Step 4: Retrieve vector passages
        passages = self._retrieve_vector_passages(query, metadata_filter, notes)
        
        # Step 5: Apply token budget
        if query.max_prompt_tokens:
            kg_slice, passages = self._apply_token_budget(
                kg_slice, passages, query.max_prompt_tokens, notes
            )
        
        return ContextBundle(
            kg_slice=kg_slice,
            passages=passages,
            notes=notes
        )
    
    def _expand_seeds(self, query: RagQuery, graph: GraphEngine,
                     wrapper: Optional[Any], notes: List[str]) -> List[str]:
        """Expand seed nodes using KG"""
        seeds = query.kg_seeds or []
        
        # Use wrapper expansion if available
        if wrapper and hasattr(wrapper, 'expand_seeds'):
            try:
                expanded = wrapper.expand_seeds(graph, seeds, self.config.dict())
                notes.append(f"Wrapper expanded {len(seeds)} seeds to {len(expanded)} nodes")
                return expanded
            except Exception as e:
                logger.warning(f"Wrapper expansion failed: {e}")
        
        # Default expansion: include seeds and their neighbors
        expanded = set(seeds)
        
        for seed in seeds:
            if graph.get_node(seed):
                # Add neighbors within expand_hops
                neighbors = graph.neighbors(seed)
                expanded.update(neighbors)
        
        expanded_list = list(expanded)
        notes.append(f"Default expansion: {len(seeds)} → {len(expanded_list)} nodes")
        
        return expanded_list
    
    def _extract_kg_slice(self, seeds: List[str], graph: GraphEngine,
                         notes: List[str]) -> Any:
        """Extract KG subgraph slice"""
        if not seeds:
            # Return empty graph
            from ..graph_engine.graph_builder import GraphSnapshot
            return GraphSnapshot(nodes=[], edges=[], metadata={})
        
        # Create subgraph
        subgraph = graph.subgraph(
            seeds,
            depth=self.config.expand_hops,
            edge_labels=self.config.allowed_edge_labels,
            max_nodes=self.config.max_kg_nodes
        )
        
        # Convert to snapshot
        snapshot = subgraph.to_json()
        
        notes.append(
            f"KG slice: {len(snapshot['nodes'])} nodes, "
            f"{len(snapshot['edges'])} edges"
        )
        
        return snapshot
    
    def _build_metadata_filter(self, kg_slice: Any, wrapper: Optional[Any],
                              scope: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Build metadata filter for vector search"""
        filter_dict = {}
        
        # Add wrapper filter if available
        if wrapper and hasattr(wrapper, 'build_metadata_filter'):
            try:
                wrapper_filter = wrapper.build_metadata_filter(kg_slice)
                filter_dict.update(wrapper_filter)
            except Exception as e:
                logger.warning(f"Wrapper filter failed: {e}")
        
        # Extract node IDs from KG slice for filtering
        node_ids = [node["id"] for node in kg_slice.get("nodes", [])]
        if node_ids:
            filter_dict["node_ids"] = {"$in": node_ids}
        
        # Add query scope
        if scope:
            filter_dict.update(scope)
        
        return filter_dict
    
    def _retrieve_vector_passages(self, query: RagQuery,
                                 filter_dict: Dict[str, Any],
                                 notes: List[str]) -> List[VectorHit]:
        """Retrieve passages from vector store"""
        if not self.vector_store or not self.config.route_by_metadata:
            return []
        
        try:
            passages = self.vector_store.search(
                query=query.text_query,
                filter=filter_dict if self.config.route_by_metadata else None,
                k=self.config.vector_k
            )
            
            notes.append(f"Retrieved {len(passages)} vector passages")
            return passages
        
        except Exception as e:
            logger.error(f"Vector retrieval failed: {e}")
            notes.append(f"Vector retrieval failed: {e}")
            return []
    
    def _apply_token_budget(self, kg_slice: Any, passages: List[VectorHit],
                           max_tokens: int, notes: List[str]) -> Tuple[Any, List[VectorHit]]:
        """Apply token budget to context"""
        from ..utils.text_splitter import TextSplitter
        
        # Estimate tokens
        kg_text = json.dumps(kg_slice, ensure_ascii=False)
        passages_text = " ".join([p.text for p in passages])
        
        total_tokens = TextSplitter.estimate_tokens(kg_text + " " + passages_text)
        
        if total_tokens <= max_tokens:
            notes.append(f"Token estimate: {total_tokens}/{max_tokens}")
            return kg_slice, passages
        
        notes.append(f"Token estimate: {total_tokens}/{max_tokens} (truncating)")
        
        # Truncate passages first (they're usually larger)
        target_passage_tokens = int(max_tokens * 0.7)  # 70% for passages
        truncated_passages = []
        
        current_tokens = 0
        for passage in passages:
            passage_tokens = TextSplitter.estimate_tokens(passage.text)
            
            if current_tokens + passage_tokens <= target_passage_tokens:
                truncated_passages.append(passage)
                current_tokens += passage_tokens
            else:
                # Truncate this passage
                remaining = target_passage_tokens - current_tokens
                if remaining > 20:  # At least 20 tokens
                    truncated_text = TextSplitter.truncate_by_tokens(
                        passage.text, remaining
                    )
                    truncated_passage = VectorHit(
                        id=passage.id,
                        text=truncated_text + "...",
                        score=passage.score,
                        metadata=passage.metadata
                    )
                    truncated_passages.append(truncated_passage)
                break
        
        # If still over budget, truncate KG slice
        remaining_budget = max_tokens - current_tokens
        if remaining_budget < TextSplitter.estimate_tokens(json.dumps(kg_slice)):
            # Reduce KG nodes
            max_kg_nodes = max(1, int(len(kg_slice.get("nodes", [])) * 0.7))
            kg_slice["nodes"] = kg_slice.get("nodes", [])[:max_kg_nodes]
            
            # Keep only edges between remaining nodes
            remaining_ids = {node["id"] for node in kg_slice["nodes"]}
            kg_slice["edges"] = [
                edge for edge in kg_slice.get("edges", [])
                if edge["source"] in remaining_ids and edge["target"] in remaining_ids
            ]
        
        return kg_slice, truncated_passages
    
    def check_consistency(self, text: str, graph: GraphEngine,
                         wrapper: Optional[Any] = None) -> Dict[str, Any]:
        """
        Check consistency of generated text with KG
        
        Args:
            text: Generated text to check
            graph: GraphEngine instance
            wrapper: Optional domain wrapper
            
        Returns:
            Consistency check results
        """
        if wrapper and hasattr(wrapper, 'check_consistency'):
            try:
                result = wrapper.check_consistency(text, graph)
                return result
            except Exception as e:
                logger.warning(f"Wrapper consistency check failed: {e}")
        
        # Default consistency check: structural validation
        validation = graph.validate_structure()
        
        return {
            "ok": validation["ok"],
            "issues": validation["issues"],
            "wrapper_used": wrapper is not None
        }