# RAG Engine Specification

## Overview

The RAG Engine implements Retrieval Augmented Generation by combining information retrieval from knowledge graphs with language model generation.

## Components

### 1. Retriever

**Purpose**: Retrieve relevant information from the knowledge graph.

**Retrieval Strategies**:

#### Keyword-Based Retrieval
- Match query keywords against node properties
- Fast, deterministic results
- Good for exact matches

#### Semantic Similarity Retrieval
- Use embeddings for similarity matching
- Find conceptually related information
- Uses cosine distance

#### Hybrid Retrieval
- Combine keyword and semantic approaches
- Weight and normalize results
- Best overall performance

**Methods**:
- `retrieve_by_keyword(query)`: Keyword search
- `retrieve_by_semantic_similarity(query, query_embedding)`: Semantic search
- `retrieve_neighbors(node_id, depth)`: Get neighboring nodes
- `retrieve_context(query, query_embedding)`: Comprehensive context retrieval
- `hybrid_retrieve(query, query_embedding)`: Hybrid search

**Configuration**:
```yaml
rag_engine:
  retriever_type: "hybrid"  # hybrid, bm25, semantic
  top_k: 5
  similarity_threshold: 0.3
```

**Example**:
```python
from src.rag_engine import Retriever

retriever = Retriever(graph=G, embeddings=embeddings, top_k=5)
results = retriever.hybrid_retrieve("physics", query_embedding)
```

### 2. ContextBuilder

**Purpose**: Build context from retrieved information for LLM consumption.

**Context Types**:

#### From Nodes
- Combine node properties into text
- Format for readability

#### From Graph Data
- Include nodes and their relationships
- Preserve structural information

#### Enriched Context
- Add metadata and auxiliary information
- Support multiple context window sizes

**Methods**:
- `build_from_nodes(nodes)`: Build from node list
- `build_from_graph_data(nodes, edges)`: Build from graph structure
- `build_context_window(items, max_length)`: Build with size limit
- `summarize_context(context, max_sentences)`: Summarize to key points
- `enrich_context(context, additional_info)`: Add extra information
- `format_for_llm(context)`: Format for LLM input

**Example**:
```python
from src.rag_engine import ContextBuilder

builder = ContextBuilder()
context = builder.build_from_nodes(retrieved_nodes)
formatted = builder.format_for_llm(context)
```

### 3. LLMInterface

**Purpose**: Interface with language models for generation.

**Supported Providers**:
- OpenAI (GPT-3.5, GPT-4)
- Hugging Face (open source models)
- Custom endpoints

**LLM Models**:
```yaml
llm:
  provider: "openai"
  model_name: "gpt-3.5-turbo"
  temperature: 0.7
  max_tokens: 2048
```

**Methods**:
- `generate(prompt, system_prompt, temperature, max_tokens)`: Generate text
- `generate_streaming(prompt, system_prompt, temperature)`: Streaming generation
- `count_tokens(text)`: Estimate token count
- `set_model(model_name)`: Switch models

**Parameters**:
- **temperature**: Sampling temperature (0-1, default 0.7)
- **max_tokens**: Maximum response length
- **top_p**: Nucleus sampling parameter
- **presence_penalty**: Penalty for repeated tokens

**Example**:
```python
from src.rag_engine import LLMInterface

llm = LLMInterface(provider='openai', model_name='gpt-3.5-turbo')
response = llm.generate(prompt, temperature=0.7, max_tokens=500)
```

### 4. Generator

**Purpose**: Combine retriever, context builder, and LLM for end-to-end generation.

**Workflow**:
1. Retrieve relevant information
2. Build context from retrieved data
3. Format prompt with context
4. Generate response using LLM

**Methods**:
- `generate(query, system_prompt, rag_prompt_template)`: Generate response
- `generate_with_streaming(query, system_prompt)`: Streaming generation
- `generate_with_followup(query, followup)`: Handle follow-up questions
- `generate_summary(text)`: Generate summary

**Prompt Templates**:

**Default RAG Prompt**:
```
Based on the following context, answer the question:

Context:
{context}

Question: {question}

Answer:
```

**Custom Prompt Template**:
```
{custom_template}

Context:
{context}

Question: {question}
```

**Example**:
```python
from src.rag_engine import Generator

generator = Generator(retriever, context_builder, llm)
response = generator.generate("What is quantum computing?")
```

## RAG Pipeline Flow

```
User Query
    ↓
[Retriever]
├─ Keyword search
├─ Semantic search
└─ Hybrid combination
    ↓
[ContextBuilder]
├─ Format retrieved data
├─ Add metadata
└─ Size optimization
    ↓
[Prompt Formatting]
├─ System prompt
├─ Context
└─ Question
    ↓
[LLMInterface]
├─ Send to model
├─ Handle streaming
└─ Get response
    ↓
Response to User
```

## Configuration

RAG Engine configuration:

```yaml
rag_engine:
  retriever_type: "hybrid"
  top_k: 5
  similarity_threshold: 0.3

llm:
  provider: "openai"
  model_name: "gpt-3.5-turbo"
  temperature: 0.7
  max_tokens: 2048

embeddings:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  dimension: 384
  batch_size: 32
```

## Performance Optimization

### Retrieval
- Use semantic similarity for better relevance
- Implement result caching
- Batch process queries

### Context Building
- Limit context window size
- Summarize long contexts
- Remove redundant information

### Generation
- Use streaming for long responses
- Cache embeddings
- Batch prompt processing

## Error Handling

1. **No Results**: Provide default response
2. **API Errors**: Retry with exponential backoff
3. **Invalid Prompts**: Log and fallback
4. **Rate Limits**: Implement queuing

## Metrics

### Retrieval Metrics
- Precision@k
- Recall@k
- NDCG (Normalized Discounted Cumulative Gain)

### Generation Metrics
- BLEU score
- ROUGE score
- Exact match rate
- Human evaluation

## Best Practices

1. **Context Quality**: Ensure high-quality context retrieval
2. **Prompt Engineering**: Optimize prompt templates
3. **Temperature Tuning**: Adjust for task requirements
4. **Streaming**: Use for long responses
5. **Caching**: Cache common queries and embeddings

## Extension Points

1. Add custom retrievers
2. Implement new context builders
3. Support additional LLM providers
4. Create domain-specific generators
5. Add evaluation metrics
