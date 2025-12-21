"""
Context Builder: Assemble context for LLM generation
"""

from typing import Dict, List, Any, Optional
import json
import logging
from dataclasses import dataclass
from ..rag_engine.retriever import ContextBundle, VectorHit

logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    Build context for LLM generation from KG slice and vector passages
    """
    
    @staticmethod
    def build_prompt_context(bundle: ContextBundle, 
                            include_kg: bool = True,
                            include_passages: bool = True,
                            max_tokens: Optional[int] = None) -> str:
        """
        Build prompt context from context bundle
        
        Args:
            bundle: Context bundle
            include_kg: Whether to include KG context
            include_passages: Whether to include vector passages
            max_tokens: Maximum tokens in context
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Add KG context
        if include_kg and bundle.kg_slice:
            kg_context = ContextBuilder._format_kg_context(bundle.kg_slice)
            context_parts.append(kg_context)
        
        # Add vector passages
        if include_passages and bundle.passages:
            passages_context = ContextBuilder._format_passages_context(bundle.passages)
            context_parts.append(passages_context)
        
        # Add notes if any
        if bundle.notes:
            notes_context = "## Notes\n" + "\n".join(f"- {note}" for note in bundle.notes)
            context_parts.append(notes_context)
        
        # Combine context
        context = "\n\n".join(context_parts)
        
        # Apply token limit if specified
        if max_tokens:
            from ..utils.text_splitter import TextSplitter
            context = TextSplitter.truncate_by_tokens(context, max_tokens)
        
        return context
    
    @staticmethod
    def _format_kg_context(kg_slice: Dict[str, Any]) -> str:
        """Format KG slice for context"""
        nodes = kg_slice.get("nodes", [])
        edges = kg_slice.get("edges", [])
        
        if not nodes and not edges:
            return "## Knowledge Graph Context\nNo graph context available."
        
        context = ["## Knowledge Graph Context"]
        
        # Add nodes
        if nodes:
            context.append("\n### Entities:")
            for node in nodes[:20]:  # Limit to 20 nodes for brevity
                node_str = f"- {node['label']}: {node['id']}"
                
                # Add key properties
                props = node.get("properties", {})
                key_props = []
                for key, value in props.items():
                    if isinstance(value, (str, int, float)) and len(str(value)) < 50:
                        key_props.append(f"{key}={value}")
                
                if key_props:
                    node_str += f" ({', '.join(key_props)})"
                
                context.append(node_str)
            
            if len(nodes) > 20:
                context.append(f"... and {len(nodes) - 20} more entities")
        
        # Add edges
        if edges:
            context.append("\n### Relationships:")
            for edge in edges[:30]:  # Limit to 30 edges
                edge_str = f"- {edge['source']} --[{edge['label']}]--> {edge['target']}"
                
                # Add key properties
                props = edge.get("properties", {})
                key_props = []
                for key, value in props.items():
                    if isinstance(value, (str, int, float)) and len(str(value)) < 50:
                        key_props.append(f"{key}={value}")
                
                if key_props:
                    edge_str += f" ({', '.join(key_props)})"
                
                context.append(edge_str)
            
            if len(edges) > 30:
                context.append(f"... and {len(edges) - 30} more relationships")
        
        # Add graph statistics
        context.append(f"\n### Graph Summary")
        context.append(f"- Entities: {len(nodes)}")
        context.append(f"- Relationships: {len(edges)}")
        
        # Identify central nodes (by degree)
        if nodes and edges:
            try:
                # Simple centrality: count edges per node
                node_degrees = {}
                for edge in edges:
                    node_degrees[edge["source"]] = node_degrees.get(edge["source"], 0) + 1
                    node_degrees[edge["target"]] = node_degrees.get(edge["target"], 0) + 1
                
                # Find top nodes
                top_nodes = sorted(node_degrees.items(), key=lambda x: x[1], reverse=True)[:3]
                if top_nodes:
                    context.append("- Key entities:")
                    for node_id, degree in top_nodes:
                        # Find node label
                        node_label = next(
                            (n["label"] for n in nodes if n["id"] == node_id),
                            node_id
                        )
                        context.append(f"  - {node_label} ({degree} connections)")
            except:
                pass
        
        return "\n".join(context)
    
    @staticmethod
    def _format_passages_context(passages: List[VectorHit]) -> str:
        """Format vector passages for context"""
        if not passages:
            return "## Retrieved Passages\nNo passages available."
        
        context = ["## Retrieved Passages"]
        
        for i, passage in enumerate(passages):
            # Format passage with metadata
            passage_text = passage.text.strip()
            
            # Add metadata if available
            meta_info = []
            if passage.metadata:
                for key, value in passage.metadata.items():
                    if key in ['source', 'title', 'author', 'date']:
                        meta_info.append(f"{key}: {value}")
            
            if meta_info:
                passage_header = f"**Passage {i+1}** ({', '.join(meta_info)})"
            else:
                passage_header = f"**Passage {i+1}**"
            
            # Add relevance score if significant
            if passage.score < 0.95:  # Only show if not near perfect
                passage_header += f" [Relevance: {passage.score:.2f}]"
            
            context.append(f"\n{passage_header}")
            context.append(f"{passage_text}")
            
            # Limit total passages in context
            if i >= 9:  # Max 10 passages
                if len(passages) > 10:
                    context.append(f"\n... and {len(passages) - 10} more passages")
                break
        
        return "\n".join(context)
    
    @staticmethod
    def build_summary_context(bundle: ContextBundle, max_length: int = 500) -> str:
        """
        Build summarized context
        
        Args:
            bundle: Context bundle
            max_length: Maximum character length
            
        Returns:
            Summarized context
        """
        from ..utils.text_splitter import TextSplitter
        
        # Extract key information
        summary_parts = []
        
        # Summarize KG
        if bundle.kg_slice:
            nodes = bundle.kg_slice.get("nodes", [])
            edges = bundle.kg_slice.get("edges", [])
            
            if nodes:
                # Group nodes by label
                labels = {}
                for node in nodes:
                    label = node.get("label", "Unknown")
                    labels[label] = labels.get(label, 0) + 1
                
                label_summary = ", ".join([f"{count} {label}" for label, count in labels.items()])
                summary_parts.append(f"Knowledge Graph: {len(nodes)} entities ({label_summary}), {len(edges)} relationships")
                
                # Mention key entities
                key_entities = []
                for node in nodes[:5]:  # First 5 nodes
                    name = node.get("properties", {}).get("name", node["id"])
                    label = node.get("label", "")
                    key_entities.append(f"{name} ({label})")
                
                if key_entities:
                    summary_parts.append(f"Key entities: {', '.join(key_entities)}")
        
        # Summarize passages
        if bundle.passages:
            passage_count = len(bundle.passages)
            summary_parts.append(f"Retrieved {passage_count} relevant passages")
            
            # Extract key themes from passages
            if passage_count > 0:
                # Use first few passages for summary
                sample_texts = [p.text[:100] for p in bundle.passages[:3]]
                themes = ContextBuilder._extract_themes(sample_texts)
                if themes:
                    summary_parts.append(f"Themes: {', '.join(themes)}")
        
        # Combine summary
        summary = ". ".join(summary_parts)
        
        # Truncate if needed
        if len(summary) > max_length:
            summary = summary[:max_length-3] + "..."
        
        return summary
    
    @staticmethod
    def _extract_themes(texts: List[str], max_themes: int = 3) -> List[str]:
        """Extract common themes from texts"""
        if not texts:
            return []
        
        # Simple keyword extraction (in practice, use NLP)
        common_words = set([
            'the', 'and', 'is', 'in', 'to', 'of', 'a', 'for', 'on', 'with',
            'as', 'by', 'at', 'an', 'from', 'that', 'this', 'which', 'it'
        ])
        
        # Count word frequencies
        from collections import Counter
        word_counts = Counter()
        
        for text in texts:
            words = text.lower().split()
            filtered_words = [w for w in words if w not in common_words and len(w) > 3]
            word_counts.update(filtered_words)
        
        # Get most common words as themes
        themes = [word for word, count in word_counts.most_common(max_themes)]
        return themes
    
    @staticmethod
    def create_prompt_template(context: str, query: str, 
                              system_prompt: Optional[str] = None) -> str:
        """
        Create complete prompt with context and query
        
        Args:
            context: Formatted context
            query: User query
            system_prompt: Optional system prompt
            
        Returns:
            Complete prompt
        """
        if system_prompt:
            prompt = f"{system_prompt}\n\n"
        else:
            prompt = "You are a knowledgeable assistant with access to structured knowledge and retrieved information.\n\n"
        
        prompt += f"{context}\n\n"
        prompt += f"## Question\n{query}\n\n"
        prompt += "## Response\n"
        
        return prompt