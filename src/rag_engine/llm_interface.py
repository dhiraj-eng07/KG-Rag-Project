"""
LLM Interface: Interface with various LLM providers
"""

from typing import Dict, List, Any, Optional, Union, AsyncGenerator
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pydantic import BaseModel, Field
import os

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """LLM response structure"""
    text: str
    model: str
    usage: Dict[str, int]
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class LLMConfig(BaseModel):
    """LLM configuration"""
    provider: str = "openai"
    model: str = "gpt-3.5-turbo"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1000, ge=1, le=32000)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    timeout: int = Field(default=30, ge=1, le=300)


class LLMInterface(ABC):
    """Abstract base class for LLM interfaces"""
    
    @abstractmethod
    def generate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Generate text from prompt"""
        pass
    
    @abstractmethod
    async def agenerate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Async generate text from prompt"""
        pass
    
    @abstractmethod
    def stream(self, prompt: str, config: Optional[LLMConfig] = None) -> AsyncGenerator[str, None]:
        """Stream generated text"""
        pass


class OpenAILLM(LLMInterface):
    """OpenAI LLM interface"""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        self._client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize OpenAI client"""
        try:
            from openai import OpenAI
            from openai import AsyncOpenAI
            
            api_key = self.config.api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                logger.warning("OpenAI API key not provided")
                return
            
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.config.api_base,
                timeout=self.config.timeout
            )
            self._async_client = AsyncOpenAI(
                api_key=api_key,
                base_url=self.config.api_base,
                timeout=self.config.timeout
            )
            
            logger.info(f"Initialized OpenAI client with model: {self.config.model}")
            
        except ImportError:
            logger.error("OpenAI package not installed. Install with: pip install openai")
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
    
    def generate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Generate text using OpenAI"""
        if not self._client:
            return LLMResponse(
                text="Error: OpenAI client not initialized",
                model="error",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
        
        effective_config = config or self.config
        
        try:
            response = self._client.chat.completions.create(
                model=effective_config.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=effective_config.temperature,
                max_tokens=effective_config.max_tokens,
                top_p=effective_config.top_p,
                frequency_penalty=effective_config.frequency_penalty,
                presence_penalty=effective_config.presence_penalty
            )
            
            return LLMResponse(
                text=response.choices[0].message.content,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                metadata={
                    "finish_reason": response.choices[0].finish_reason,
                    "id": response.id
                }
            )
        
        except Exception as e:
            logger.error(f"OpenAI generation failed: {e}")
            return LLMResponse(
                text=f"Error: {str(e)}",
                model=effective_config.model,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
    
    async def agenerate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Async generate text using OpenAI"""
        if not self._async_client:
            return LLMResponse(
                text="Error: OpenAI client not initialized",
                model="error",
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
        
        effective_config = config or self.config
        
        try:
            response = await self._async_client.chat.completions.create(
                model=effective_config.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=effective_config.temperature,
                max_tokens=effective_config.max_tokens,
                top_p=effective_config.top_p,
                frequency_penalty=effective_config.frequency_penalty,
                presence_penalty=effective_config.presence_penalty
            )
            
            return LLMResponse(
                text=response.choices[0].message.content,
                model=response.model,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                metadata={
                    "finish_reason": response.choices[0].finish_reason,
                    "id": response.id
                }
            )
        
        except Exception as e:
            logger.error(f"OpenAI async generation failed: {e}")
            return LLMResponse(
                text=f"Error: {str(e)}",
                model=effective_config.model,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
    
    async def stream(self, prompt: str, config: Optional[LLMConfig] = None) -> AsyncGenerator[str, None]:
        """Stream generated text"""
        if not self._async_client:
            yield "Error: OpenAI client not initialized"
            return
        
        effective_config = config or self.config
        
        try:
            stream = await self._async_client.chat.completions.create(
                model=effective_config.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=effective_config.temperature,
                max_tokens=effective_config.max_tokens,
                stream=True
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        
        except Exception as e:
            logger.error(f"OpenAI streaming failed: {e}")
            yield f"Error: {str(e)}"


class AnthropicLLM(LLMInterface):
    """Anthropic Claude LLM interface"""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig(provider="anthropic", model="claude-3-sonnet-20240229")
        self._client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Anthropic client"""
        try:
            import anthropic
            
            api_key = self.config.api_key or os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                logger.warning("Anthropic API key not provided")
                return
            
            self._client = anthropic.Anthropic(
                api_key=api_key,
                base_url=self.config.api_base,
                timeout=self.config.timeout
            )
            
            logger.info(f"Initialized Anthropic client with model: {self.config.model}")
            
        except ImportError:
            logger.error("Anthropic package not installed. Install with: pip install anthropic")
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic client: {e}")
    
    def generate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Generate text using Anthropic Claude"""
        if not self._client:
            return LLMResponse(
                text="Error: Anthropic client not initialized",
                model="error",
                usage={"input_tokens": 0, "output_tokens": 0}
            )
        
        effective_config = config or self.config
        
        try:
            response = self._client.messages.create(
                model=effective_config.model,
                max_tokens=effective_config.max_tokens,
                temperature=effective_config.temperature,
                top_p=effective_config.top_p,
                system="You are a helpful assistant.",
                messages=[{"role": "user", "content": prompt}]
            )
            
            return LLMResponse(
                text=response.content[0].text,
                model=response.model,
                usage={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens
                },
                metadata={
                    "stop_reason": response.stop_reason,
                    "id": response.id
                }
            )
        
        except Exception as e:
            logger.error(f"Anthropic generation failed: {e}")
            return LLMResponse(
                text=f"Error: {str(e)}",
                model=effective_config.model,
                usage={"input_tokens": 0, "output_tokens": 0}
            )
    
    async def agenerate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Async generate text using Anthropic"""
        # Anthropic's SDK might not have async support in all versions
        # Fall back to synchronous for now
        return self.generate(prompt, config)
    
    async def stream(self, prompt: str, config: Optional[LLMConfig] = None) -> AsyncGenerator[str, None]:
        """Stream generated text from Anthropic"""
        if not self._client:
            yield "Error: Anthropic client not initialized"
            return
        
        effective_config = config or self.config
        
        try:
            with self._client.messages.stream(
                model=effective_config.model,
                max_tokens=effective_config.max_tokens,
                temperature=effective_config.temperature,
                system="You are a helpful assistant.",
                messages=[{"role": "user", "content": prompt}]
            ) as stream:
                for text in stream.text_stream:
                    yield text
        
        except Exception as e:
            logger.error(f"Anthropic streaming failed: {e}")
            yield f"Error: {str(e)}"


class LocalLLM(LLMInterface):
    """Local LLM interface (Ollama, vLLM, etc.)"""
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig(provider="local", model="llama2")
        self._client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize local LLM client"""
        # Try Ollama first
        try:
            import ollama
            self._client_type = "ollama"
            self._client = ollama
            logger.info(f"Initialized Ollama client with model: {self.config.model}")
            return
        except ImportError:
            pass
        
        # Try vLLM
        try:
            from vllm import LLM, SamplingParams
            self._client_type = "vllm"
            self._client = LLM(model=self.config.model)
            logger.info(f"Initialized vLLM client with model: {self.config.model}")
            return
        except ImportError:
            pass
        
        logger.warning("No local LLM client found. Install ollama or vllm.")
    
    def generate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Generate text using local LLM"""
        if not self._client:
            return LLMResponse(
                text="Error: Local LLM client not initialized",
                model="error",
                usage={"tokens": 0}
            )
        
        effective_config = config or self.config
        
        try:
            if self._client_type == "ollama":
                response = self._client.generate(
                    model=effective_config.model,
                    prompt=prompt,
                    options={
                        "temperature": effective_config.temperature,
                        "num_predict": effective_config.max_tokens,
                        "top_p": effective_config.top_p
                    }
                )
                
                return LLMResponse(
                    text=response["response"],
                    model=response["model"],
                    usage={"tokens": response.get("total_duration", 0)},
                    metadata={"done": response.get("done", True)}
                )
            
            elif self._client_type == "vllm":
                from vllm import SamplingParams
                
                sampling_params = SamplingParams(
                    temperature=effective_config.temperature,
                    max_tokens=effective_config.max_tokens,
                    top_p=effective_config.top_p
                )
                
                outputs = self._client.generate([prompt], sampling_params)
                
                return LLMResponse(
                    text=outputs[0].outputs[0].text,
                    model=effective_config.model,
                    usage={"tokens": len(outputs[0].outputs[0].token_ids)},
                    metadata={"finish_reason": outputs[0].outputs[0].finish_reason}
                )
        
        except Exception as e:
            logger.error(f"Local LLM generation failed: {e}")
            return LLMResponse(
                text=f"Error: {str(e)}",
                model=effective_config.model,
                usage={"tokens": 0}
            )
    
    async def agenerate(self, prompt: str, config: Optional[LLMConfig] = None) -> LLMResponse:
        """Async generate text using local LLM"""
        # Most local LLMs don't have async APIs
        return self.generate(prompt, config)
    
    async def stream(self, prompt: str, config: Optional[LLMConfig] = None) -> AsyncGenerator[str, None]:
        """Stream generated text from local LLM"""
        if not self._client or self._client_type != "ollama":
            yield "Error: Streaming not supported for this local LLM"
            return
        
        effective_config = config or self.config
        
        try:
            stream = self._client.generate(
                model=effective_config.model,
                prompt=prompt,
                options={
                    "temperature": effective_config.temperature,
                    "num_predict": effective_config.max_tokens,
                    "top_p": effective_config.top_p
                },
                stream=True
            )
            
            for chunk in stream:
                if "response" in chunk:
                    yield chunk["response"]
        
        except Exception as e:
            logger.error(f"Local LLM streaming failed: {e}")
            yield f"Error: {str(e)}"


class LLMFactory:
    """Factory for creating LLM interfaces"""
    
    @staticmethod
    def create_llm(config: Optional[LLMConfig] = None) -> LLMInterface:
        """
        Create LLM interface based on configuration
        
        Args:
            config: LLM configuration
            
        Returns:
            LLMInterface instance
        """
        config = config or LLMConfig()
        
        if config.provider.lower() == "openai":
            return OpenAILLM(config)
        elif config.provider.lower() == "anthropic":
            return AnthropicLLM(config)
        elif config.provider.lower() == "local":
            return LocalLLM(config)
        else:
            logger.warning(f"Unknown provider: {config.provider}. Falling back to OpenAI.")
            return OpenAILLM(config)
    
    @staticmethod
    def create_from_env() -> LLMInterface:
        """
        Create LLM interface from environment variables
        
        Returns:
            LLMInterface instance
        """
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        model = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
        
        config = LLMConfig(
            provider=provider,
            model=model,
            api_key=os.getenv(f"{provider.upper()}_API_KEY"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1000"))
        )
        
        return LLMFactory.create_llm(config)