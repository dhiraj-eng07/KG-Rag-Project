"""
Tests for LLM Interface
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
import os
from typing import Dict, Any

from src.rag_engine.llm_interface import (
    LLMInterface, OpenAILLM, AnthropicLLM, LocalLLM,
    LLMFactory, LLMConfig, LLMResponse
)


class TestLLMConfig:
    """Test LLM configuration"""
    
    def test_default_config(self):
        """Test default configuration"""
        config = LLMConfig()
        
        assert config.provider == "openai"
        assert config.model == "gpt-3.5-turbo"
        assert config.temperature == 0.1
        assert config.max_tokens == 1000
    
    def test_custom_config(self):
        """Test custom configuration"""
        config = LLMConfig(
            provider="anthropic",
            model="claude-3-sonnet",
            temperature=0.5,
            max_tokens=2000,
            api_key="test-key"
        )
        
        assert config.provider == "anthropic"
        assert config.model == "claude-3-sonnet"
        assert config.temperature == 0.5
        assert config.max_tokens == 2000
        assert config.api_key == "test-key"
    
    def test_validation(self):
        """Test configuration validation"""
        # Valid config should pass
        LLMConfig(temperature=0.0)
        LLMConfig(temperature=2.0)
        LLMConfig(max_tokens=1)
        LLMConfig(max_tokens=32000)
        
        # Invalid config should raise error
        with pytest.raises(Exception):
            LLMConfig(temperature=-0.1)
        
        with pytest.raises(Exception):
            LLMConfig(temperature=2.1)
        
        with pytest.raises(Exception):
            LLMConfig(max_tokens=0)
        
        with pytest.raises(Exception):
            LLMConfig(max_tokens=32001)


class TestLLMFactory:
    """Test LLM factory"""
    
    def test_create_openai(self):
        """Test creating OpenAI LLM"""
        config = LLMConfig(provider="openai")
        llm = LLMFactory.create_llm(config)
        
        assert isinstance(llm, OpenAILLM)
    
    def test_create_anthropic(self):
        """Test creating Anthropic LLM"""
        config = LLMConfig(provider="anthropic")
        llm = LLMFactory.create_llm(config)
        
        assert isinstance(llm, AnthropicLLM)
    
    def test_create_local(self):
        """Test creating local LLM"""
        config = LLMConfig(provider="local")
        llm = LLMFactory.create_llm(config)
        
        assert isinstance(llm, LocalLLM)
    
    def test_create_from_env(self):
        """Test creating LLM from environment"""
        # Set environment variables
        os.environ["LLM_PROVIDER"] = "openai"
        os.environ["LLM_MODEL"] = "gpt-4"
        os.environ["OPENAI_API_KEY"] = "test-key"
        
        llm = LLMFactory.create_from_env()
        
        assert isinstance(llm, LLMInterface)
        
        # Clean up
        del os.environ["LLM_PROVIDER"]
        del os.environ["LLM_MODEL"]
        del os.environ["OPENAI_API_KEY"]


class TestOpenAILLM:
    """Test OpenAI LLM interface"""
    
    @patch('src.rag_engine.llm_interface.OpenAI')
    def test_initialization(self, mock_openai):
        """Test OpenAI LLM initialization"""
        config = LLMConfig(api_key="test-key")
        llm = OpenAILLM(config)
        
        # Should initialize OpenAI client
        assert mock_openai.called
    
    @patch('src.rag_engine.llm_interface.OpenAI')
    def test_generate_success(self, mock_openai):
        """Test successful text generation"""
        # Mock response
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content="Generated text"))]
        mock_response.model = "gpt-3.5-turbo"
        mock_response.usage = Mock(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        mock_response.id = "test-id"
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        config = LLMConfig(api_key="test-key")
        llm = OpenAILLM(config)
        llm._client = mock_client  # Use mocked client
        
        response = llm.generate("Test prompt")
        
        assert isinstance(response, LLMResponse)
        assert response.text == "Generated text"
        assert response.model == "gpt-3.5-turbo"
        assert response.usage["prompt_tokens"] == 10
        assert response.usage["completion_tokens"] == 20
        assert response.metadata["id"] == "test-id"
        
        # Verify API call
        mock_client.chat.completions.create.assert_called_once()
    
    @patch('src.rag_engine.llm_interface.OpenAI')
    def test_generate_failure(self, mock_openai):
        """Test text generation failure"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("API error")
        mock_openai.return_value = mock_client
        
        config = LLMConfig(api_key="test-key")
        llm = OpenAILLM(config)
        llm._client = mock_client
        
        response = llm.generate("Test prompt")
        
        assert "Error" in response.text
        assert response.model == config.model
    
    @pytest.mark.asyncio
    @patch('src.rag_engine.llm_interface.AsyncOpenAI')
    async def test_async_generate(self, mock_async_openai):
        """Test async text generation"""
        # Mock async response
        mock_response = AsyncMock()
        mock_response.choices = [Mock(message=Mock(content="Async text"))]
        mock_response.model = "gpt-3.5-turbo"
        mock_response.usage = Mock(prompt_tokens=5, completion_tokens=15, total_tokens=20)
        
        mock_async_client = AsyncMock()
        mock_async_client.chat.completions.create.return_value = mock_response
        mock_async_openai.return_value = mock_async_client
        
        config = LLMConfig(api_key="test-key")
        llm = OpenAILLM(config)
        llm._async_client = mock_async_client
        
        response = await llm.agenerate("Test prompt")
        
        assert response.text == "Async text"
        assert response.usage["total_tokens"] == 20
    
    @pytest.mark.asyncio
    @patch('src.rag_engine.llm_interface.AsyncOpenAI')
    async def test_stream(self, mock_async_openai):
        """Test streaming generation"""
        # Mock stream response
        mock_chunk1 = Mock()
        mock_chunk1.choices = [Mock(delta=Mock(content="Streaming "))]
        
        mock_chunk2 = Mock()
        mock_chunk2.choices = [Mock(delta=Mock(content="text"))]
        
        mock_stream = AsyncMock()
        mock_stream.__aiter__.return_value = [mock_chunk1, mock_chunk2]
        
        mock_async_client = AsyncMock()
        mock_async_client.chat.completions.create.return_value = mock_stream
        mock_async_openai.return_value = mock_async_client
        
        config = LLMConfig(api_key="test-key")
        llm = OpenAILLM(config)
        llm._async_client = mock_async_client
        
        # Collect streamed text
        streamed_text = ""
        async for chunk in llm.stream("Test prompt"):
            streamed_text += chunk
        
        assert streamed_text == "Streaming text"


class TestAnthropicLLM:
    """Test Anthropic LLM interface"""
    
    @patch('src.rag_engine.llm_interface.anthropic.Anthropic')
    def test_initialization(self, mock_anthropic):
        """Test Anthropic LLM initialization"""
        config = LLMConfig(provider="anthropic", api_key="test-key")
        llm = AnthropicLLM(config)
        
        # Should initialize Anthropic client
        assert mock_anthropic.called
    
    @patch('src.rag_engine.llm_interface.anthropic.Anthropic')
    def test_generate_success(self, mock_anthropic):
        """Test successful text generation"""
        # Mock response
        mock_response = Mock()
        mock_response.content = [Mock(text="Generated text")]
        mock_response.model = "claude-3-sonnet"
        mock_response.usage = Mock(input_tokens=10, output_tokens=20)
        mock_response.stop_reason = "end_turn"
        mock_response.id = "test-id"
        
        mock_client = Mock()
        mock_client.messages.create.return_value = mock_response
        mock_anthropic.return_value = mock_client
        
        config = LLMConfig(provider="anthropic", api_key="test-key")
        llm = AnthropicLLM(config)
        llm._client = mock_client
        
        response = llm.generate("Test prompt")
        
        assert isinstance(response, LLMResponse)
        assert response.text == "Generated text"
        assert response.model == "claude-3-sonnet"
        assert response.usage["input_tokens"] == 10
        assert response.usage["output_tokens"] == 20
        assert response.metadata["stop_reason"] == "end_turn"
        
        # Verify API call
        mock_client.messages.create.assert_called_once()


class TestLocalLLM:
    """Test Local LLM interface"""
    
    @patch('src.rag_engine.llm_interface.ollama', create=True)
    def test_ollama_generate(self, mock_ollama):
        """Test Ollama text generation"""
        # Mock Ollama response
        mock_response = {
            "response": "Generated text",
            "model": "llama2",
            "total_duration": 1000
        }
        mock_ollama.generate.return_value = mock_response
        
        # Mock ollama module availability
        import sys
        sys.modules['ollama'] = mock_ollama
        
        config = LLMConfig(provider="local", model="llama2")
        llm = LocalLLM(config)
        
        response = llm.generate("Test prompt")
        
        assert response.text == "Generated text"
        assert response.model == "llama2"
        assert response.usage["tokens"] == 1000
    
    def test_fallback_initialization(self):
        """Test fallback when no local LLM available"""
        # Remove any mocked ollama/vllm modules
        import sys
        if 'ollama' in sys.modules:
            del sys.modules['ollama']
        if 'vllm' in sys.modules:
            del sys.modules['vllm']
        
        config = LLMConfig(provider="local")
        llm = LocalLLM(config)
        
        # Should initialize but have no client
        assert llm._client is None
        
        # Generation should return error response
        response = llm.generate("Test prompt")
        assert "Error" in response.text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])