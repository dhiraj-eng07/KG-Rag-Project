"""
Text Splitter: Text splitting and token counting utilities
"""

from typing import List, Dict, Any, Optional, Tuple
import re
import tiktoken
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TextSplitter:
    """
    Text splitting utilities for chunking documents
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text splitter
        
        Args:
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize tokenizer for token counting
        self.tokenizer = None
        self._initialize_tokenizer()
    
    def _initialize_tokenizer(self):
        """Initialize tokenizer for token counting"""
        try:
            # Try tiktoken first (for OpenAI models)
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except:
            # Fallback: simple tokenizer
            self.tokenizer = None
    
    def split_text(self, text: str, separator: str = "\n\n") -> List[str]:
        """
        Split text into chunks
        
        Args:
            text: Text to split
            separator: Separator to split on (preserved in chunks)
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        # Split by separator
        chunks = text.split(separator)
        
        # Recombine chunks to respect chunk_size
        combined_chunks = []
        current_chunk = ""
        
        for chunk in chunks:
            chunk_with_sep = chunk + separator
            
            # If adding this chunk would exceed chunk_size, start new chunk
            if len(current_chunk) + len(chunk_with_sep) > self.chunk_size:
                if current_chunk:
                    combined_chunks.append(current_chunk.rstrip())
                
                # Start new chunk with overlap if possible
                if self.chunk_overlap > 0 and current_chunk:
                    # Take last chunk_overlap characters from previous chunk
                    overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                    overlap_text = current_chunk[overlap_start:]
                    current_chunk = overlap_text + chunk_with_sep
                else:
                    current_chunk = chunk_with_sep
            else:
                current_chunk += chunk_with_sep
        
        # Add the last chunk
        if current_chunk:
            combined_chunks.append(current_chunk.rstrip())
        
        # Clean up chunks (remove empty strings)
        combined_chunks = [chunk for chunk in combined_chunks if chunk.strip()]
        
        logger.debug(f"Split text into {len(combined_chunks)} chunks")
        return combined_chunks
    
    def split_by_sentences(self, text: str, max_sentences: int = 10) -> List[str]:
        """
        Split text by sentences
        
        Args:
            text: Text to split
            max_sentences: Maximum sentences per chunk
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        # Simple sentence splitting (improve with NLP library if needed)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Finish current chunk
                chunks.append(' '.join(current_chunk))
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and len(current_chunk) > 1:
                    overlap_start = max(0, len(current_chunk) - 2)  # Last 2 sentences
                    current_chunk = current_chunk[overlap_start:]
                    current_length = sum(len(s) for s in current_chunk) + len(current_chunk) - 1
                else:
                    current_chunk = []
                    current_length = 0
            
            current_chunk.append(sentence)
            current_length += sentence_length + 1  # +1 for space
            
            # Check max sentences
            if len(current_chunk) >= max_sentences:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_length = 0
        
        # Add remaining sentences
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def split_by_tokens(self, text: str, token_limit: int = 1000) -> List[str]:
        """
        Split text by token count
        
        Args:
            text: Text to split
            token_limit: Maximum tokens per chunk
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        if self.tokenizer:
            # Use tiktoken for accurate token counting
            tokens = self.tokenizer.encode(text)
            
            chunks = []
            for i in range(0, len(tokens), token_limit):
                chunk_tokens = tokens[i:i + token_limit]
                chunk_text = self.tokenizer.decode(chunk_tokens)
                chunks.append(chunk_text)
            
            return chunks
        else:
            # Fallback: approximate tokens (4 chars ≈ 1 token)
            char_limit = token_limit * 4
            return self.split_text(text, "\n\n")
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Estimate number of tokens in text
        
        Args:
            text: Text to estimate
            
        Returns:
            Estimated token count
        """
        if not text:
            return 0
        
        # Try to use tiktoken if available
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))
        except:
            # Fallback: rough estimate (4 chars ≈ 1 token)
            return len(text) // 4
    
    @staticmethod
    def truncate_by_tokens(text: str, max_tokens: int) -> str:
        """
        Truncate text to maximum tokens
        
        Args:
            text: Text to truncate
            max_tokens: Maximum tokens
            
        Returns:
            Truncated text
        """
        if not text:
            return ""
        
        # Try to use tiktoken if available
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
            tokens = encoding.encode(text)
            
            if len(tokens) <= max_tokens:
                return text
            
            truncated_tokens = tokens[:max_tokens]
            truncated_text = encoding.decode(truncated_tokens)
            
            # Ensure we don't cut in middle of a word if possible
            if truncated_text and truncated_text[-1] not in ' .,;:!?':
                # Find last space
                last_space = truncated_text.rfind(' ')
                if last_space > len(truncated_text) * 0.8:  # Only if reasonable
                    truncated_text = truncated_text[:last_space]
            
            return truncated_text + "..."
        
        except:
            # Fallback: character-based truncation
            max_chars = max_tokens * 4
            if len(text) <= max_chars:
                return text
            
            truncated = text[:max_chars]
            # Find last space
            last_space = truncated.rfind(' ')
            if last_space > len(truncated) * 0.8:
                truncated = truncated[:last_space]
            
            return truncated + "..."
    
    @staticmethod
    def split_markdown(text: str, max_heading_level: int = 3) -> List[Dict[str, Any]]:
        """
        Split markdown text by headings
        
        Args:
            text: Markdown text
            max_heading_level: Maximum heading level to split on (1-6)
            
        Returns:
            List of chunks with metadata
        """
        if not text:
            return []
        
        # Pattern for headings
        heading_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
        
        chunks = []
        lines = text.split('\n')
        
        current_chunk = []
        current_heading = None
        current_level = None
        
        for line in lines:
            # Check if line is a heading
            heading_match = heading_pattern.match(line)
            
            if heading_match:
                level = len(heading_match.group(1))
                heading = heading_match.group(2).strip()
                
                # If this is a heading at or below max_heading_level, start new chunk
                if level <= max_heading_level:
                    # Save current chunk if exists
                    if current_chunk:
                        chunks.append({
                            "text": '\n'.join(current_chunk),
                            "heading": current_heading,
                            "level": current_level
                        })
                    
                    # Start new chunk
                    current_chunk = [line]
                    current_heading = heading
                    current_level = level
                else:
                    # Sub-heading, add to current chunk
                    current_chunk.append(line)
            else:
                # Regular line, add to current chunk
                current_chunk.append(line)
        
        # Add final chunk
        if current_chunk:
            chunks.append({
                "text": '\n'.join(current_chunk),
                "heading": current_heading,
                "level": current_level
            })
        
        return chunks
    
    @staticmethod
    def clean_text(text: str, 
                  remove_urls: bool = True,
                  remove_emails: bool = True,
                  remove_special_chars: bool = False) -> str:
        """
        Clean text by removing URLs, emails, etc.
        
        Args:
            text: Text to clean
            remove_urls: Whether to remove URLs
            remove_emails: Whether to remove email addresses
            remove_special_chars: Whether to remove special characters
            
        Returns:
            Cleaned text
        """
        cleaned = text
        
        if remove_urls:
            # Remove URLs
            cleaned = re.sub(r'https?://\S+', '', cleaned)
            cleaned = re.sub(r'www\.\S+', '', cleaned)
        
        if remove_emails:
            # Remove email addresses
            cleaned = re.sub(r'\S+@\S+\.\S+', '', cleaned)
        
        if remove_special_chars:
            # Remove non-alphanumeric characters (keep spaces and basic punctuation)
            cleaned = re.sub(r'[^\w\s.,!?;:]', '', cleaned)
        
        # Remove extra whitespace
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        return cleaned