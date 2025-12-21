"""
Response Generator: Generate responses using KG-RAG context
"""

from typing import Dict, List, Any, Optional, Tuple
import json
import logging
from dataclasses import dataclass
from ..rag_engine.retriever import KGRAGEngine, RagQuery, ContextBundle
from ..rag_engine.context_builder import ContextBuilder
from ..rag_engine.llm_interface import LLMInterface, LLMFactory, LLMConfig
from ..graph_engine.graph_builder import GraphEngine

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Generation result structure"""
    response: str
    context_bundle: ContextBundle
    llm_response: Any
    consistency_check: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ResponseGenerator:
    """
    Generate responses using KG-RAG context
    """
    
    def __init__(self, kg_rag_engine: Optional[KGRAGEngine] = None,
                 llm: Optional[LLMInterface] = None,
                 config: Optional[Dict[str, Any]] = None):
        self.kg_rag = kg_rag_engine or KGRAGEngine()
        self.llm = llm or LLMFactory.create_from_env()
        self.config = config or {}
        
        # Load prompts from config
        self.system_prompt = self._load_prompt("system")
        self.rag_prompt = self._load_prompt("rag")
        self.summarizer_prompt = self._load_prompt("summarizer")
        
        logger.info("Response Generator initialized")
    
    def _load_prompt(self, prompt_type: str) -> str:
        """Load prompt from file"""
        try:
            prompt_path = self.config.get(
                f"{prompt_type}_prompt_path",
                f"config/prompts/{prompt_type}_prompt.txt"
            )
            
            with open(prompt_path, 'r') as f:
                return f.read()
        except FileNotFoundError:
            # Return default prompts
            defaults = {
                "system": "You are a knowledgeable assistant with access to structured knowledge and retrieved information.",
                "rag": "Use the provided context to answer the question accurately and comprehensively.",
                "summarizer": "Summarize the key information from the context."
            }
            return defaults.get(prompt_type, "")
        except Exception as e:
            logger.warning(f"Failed to load {prompt_type} prompt: {e}")
            return ""
    
    def generate(self, query: str, graph: GraphEngine,
                kg_seeds: Optional[List[str]] = None,
                scope: Optional[Dict[str, Any]] = None,
                wrapper: Optional[Any] = None,
                check_consistency: bool = True,
                max_retries: int = 2) -> GenerationResult:
        """
        Generate response for query
        
        Args:
            query: User query
            graph: GraphEngine instance
            kg_seeds: Optional seed node IDs
            scope: Optional query scope
            wrapper: Optional domain wrapper
            check_consistency: Whether to check consistency
            max_retries: Maximum retries for consistency
            
        Returns:
            GenerationResult
        """
        # Create RAG query
        rag_query = RagQuery(
            text_query=query,
            kg_seeds=kg_seeds,
            scope=scope,
            max_prompt_tokens=self.config.get("max_prompt_tokens", 4000)
        )
        
        # Build context
        context_bundle = self.kg_rag.build_context(rag_query, graph, wrapper)
        
        # Generate response
        response, llm_response = self._generate_with_context(
            query, context_bundle, wrapper
        )
        
        # Check consistency if requested
        consistency_check = None
        if check_consistency:
            consistency_check = self.kg_rag.check_consistency(
                response, graph, wrapper
            )
            
            # Retry if inconsistent and max_retries > 0
            if (not consistency_check.get("ok", True) and 
                max_retries > 0 and 
                wrapper is not None):
                
                logger.info(f"Inconsistent response, retrying ({max_retries} retries left)")
                
                # Add consistency issues to context and retry
                retry_result = self._retry_with_feedback(
                    query, graph, context_bundle, consistency_check,
                    wrapper, max_retries - 1
                )
                
                if retry_result:
                    return retry_result
        
        return GenerationResult(
            response=response,
            context_bundle=context_bundle,
            llm_response=llm_response,
            consistency_check=consistency_check,
            metadata={
                "query": query,
                "kg_seeds": kg_seeds,
                "scope": scope,
                "wrapper_used": wrapper is not None
            }
        )
    
    def _generate_with_context(self, query: str, context_bundle: ContextBundle,
                              wrapper: Optional[Any]) -> Tuple[str, Any]:
        """Generate response using context"""
        # Build prompt
        context = ContextBuilder.build_prompt_context(
            context_bundle,
            include_kg=True,
            include_passages=True
        )
        
        prompt = ContextBuilder.create_prompt_template(
            context, query, self.system_prompt
        )
        
        # LLM configuration
        llm_config = LLMConfig(
            temperature=self.config.get("temperature", 0.1),
            max_tokens=self.config.get("max_tokens", 1000)
        )
        
        # Generate response
        llm_response = self.llm.generate(prompt, llm_config)
        response = llm_response.text
        
        # Post-process response
        response = self._post_process_response(response, context_bundle, wrapper)
        
        return response, llm_response
    
    def _retry_with_feedback(self, query: str, graph: GraphEngine,
                            context_bundle: ContextBundle,
                            consistency_check: Dict[str, Any],
                            wrapper: Any, max_retries: int) -> Optional[GenerationResult]:
        """Retry generation with consistency feedback"""
        # Add consistency issues to context notes
        if consistency_check and "issues" in consistency_check:
            feedback = "Consistency issues detected:\n" + "\n".join(
                f"- {issue}" for issue in consistency_check["issues"][:3]
            )
            context_bundle.notes.append(feedback)
        
        # Regenerate with updated context
        llm_config = LLMConfig(
            temperature=self.config.get("temperature", 0.1) * 1.5,  # Increase creativity for retry
            max_tokens=self.config.get("max_tokens", 1000)
        )
        
        context = ContextBuilder.build_prompt_context(
            context_bundle,
            include_kg=True,
            include_passages=True
        )
        
        prompt = f"{self.system_prompt}\n\n{context}\n\n"
        prompt += f"Previous response had consistency issues. Please provide a corrected response.\n\n"
        prompt += f"## Question\n{query}\n\n## Response\n"
        
        llm_response = self.llm.generate(prompt, llm_config)
        response = llm_response.text
        
        # Post-process
        response = self._post_process_response(response, context_bundle, wrapper)
        
        # Check consistency again
        new_consistency = self.kg_rag.check_consistency(response, graph, wrapper)
        
        if not new_consistency.get("ok", True) and max_retries > 0:
            # Recursive retry
            return self._retry_with_feedback(
                query, graph, context_bundle, new_consistency,
                wrapper, max_retries - 1
            )
        
        return GenerationResult(
            response=response,
            context_bundle=context_bundle,
            llm_response=llm_response,
            consistency_check=new_consistency,
            metadata={
                "query": query,
                "retry_count": self.config.get("max_retries", 2) - max_retries
            }
        )
    
    def _post_process_response(self, response: str, context_bundle: ContextBundle,
                              wrapper: Optional[Any]) -> str:
        """Post-process LLM response"""
        # Clean up response
        response = response.strip()
        
        # Remove any trailing incomplete sentences
        if response and response[-1] not in ['.', '!', '?', ':', ';']:
            # Find last sentence end
            last_period = response.rfind('.')
            last_exclamation = response.rfind('!')
            last_question = response.rfind('?')
            
            last_end = max(last_period, last_exclamation, last_question)
            if last_end > len(response) * 0.5:  # Keep if we have at least 50% complete
                response = response[:last_end + 1]
        
        # Add citations if available
        if context_bundle.passages:
            response = self._add_citations(response, context_bundle.passages)
        
        # Apply wrapper-specific post-processing
        if wrapper and hasattr(wrapper, 'post_process_response'):
            try:
                response = wrapper.post_process_response(response, context_bundle)
            except Exception as e:
                logger.warning(f"Wrapper post-processing failed: {e}")
        
        return response
    
    def _add_citations(self, response: str, passages: List[Any]) -> str:
        """Add citation markers to response"""
        # Simple citation: add passage numbers in brackets
        # In a real implementation, you'd do proper citation matching
        
        # For now, just add a note about sources
        if passages:
            unique_sources = set()
            for passage in passages:
                if passage.metadata and 'source' in passage.metadata:
                    unique_sources.add(passage.metadata['source'])
            
            if unique_sources:
                sources_str = ", ".join(sorted(unique_sources)[:3])
                if len(unique_sources) > 3:
                    sources_str += f" and {len(unique_sources) - 3} more"
                
                response += f"\n\n*Based on information from: {sources_str}*"
        
        return response
    
    async def agenerate(self, query: str, graph: GraphEngine,
                       kg_seeds: Optional[List[str]] = None,
                       scope: Optional[Dict[str, Any]] = None,
                       wrapper: Optional[Any] = None) -> GenerationResult:
        """
        Async generate response
        
        Args:
            query: User query
            graph: GraphEngine instance
            kg_seeds: Optional seed node IDs
            scope: Optional query scope
            wrapper: Optional domain wrapper
            
        Returns:
            GenerationResult
        """
        # Create RAG query
        rag_query = RagQuery(
            text_query=query,
            kg_seeds=kg_seeds,
            scope=scope,
            max_prompt_tokens=self.config.get("max_prompt_tokens", 4000)
        )
        
        # Build context
        context_bundle = self.kg_rag.build_context(rag_query, graph, wrapper)
        
        # Build prompt
        context = ContextBuilder.build_prompt_context(
            context_bundle,
            include_kg=True,
            include_passages=True
        )
        
        prompt = ContextBuilder.create_prompt_template(
            context, query, self.system_prompt
        )
        
        # LLM configuration
        llm_config = LLMConfig(
            temperature=self.config.get("temperature", 0.1),
            max_tokens=self.config.get("max_tokens", 1000)
        )
        
        # Generate response
        llm_response = await self.llm.agenerate(prompt, llm_config)
        response = llm_response.text
        
        # Post-process
        response = self._post_process_response(response, context_bundle, wrapper)
        
        return GenerationResult(
            response=response,
            context_bundle=context_bundle,
            llm_response=llm_response,
            metadata={
                "query": query,
                "kg_seeds": kg_seeds,
                "scope": scope,
                "wrapper_used": wrapper is not None,
                "async": True
            }
        )
    
    def stream(self, query: str, graph: GraphEngine,
              kg_seeds: Optional[List[str]] = None,
              scope: Optional[Dict[str, Any]] = None,
              wrapper: Optional[Any] = None) -> Any:
        """
        Stream response generation
        
        Args:
            query: User query
            graph: GraphEngine instance
            kg_seeds: Optional seed node IDs
            scope: Optional query scope
            wrapper: Optional domain wrapper
            
        Returns:
            Streaming response
        """
        # Create RAG query
        rag_query = RagQuery(
            text_query=query,
            kg_seeds=kg_seeds,
            scope=scope,
            max_prompt_tokens=self.config.get("max_prompt_tokens", 4000)
        )
        
        # Build context
        context_bundle = self.kg_rag.build_context(rag_query, graph, wrapper)
        
        # Build prompt
        context = ContextBuilder.build_prompt_context(
            context_bundle,
            include_kg=True,
            include_passages=True
        )
        
        prompt = ContextBuilder.create_prompt_template(
            context, query, self.system_prompt
        )
        
        # LLM configuration
        llm_config = LLMConfig(
            temperature=self.config.get("temperature", 0.1),
            max_tokens=self.config.get("max_tokens", 1000)
        )
        
        # Return streaming generator
        return self.llm.stream(prompt, llm_config)