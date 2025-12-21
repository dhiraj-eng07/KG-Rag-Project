# API Documentation

## Overview

The KG-RAG API provides RESTful endpoints for querying the knowledge graph and generating responses using the RAG system.

## Base URL

```
http://localhost:8000
```

## API Endpoints

### 1. Health Check

Check if the API is running and healthy.

**Endpoint**: `GET /health`

**Response**:
```json
{
  "status": "healthy",
  "message": "KG-RAG API is running"
}
```

**Status Codes**:
- 200: System is healthy
- 503: System is unhealthy

### 2. Query Endpoint

Submit a query and get a response.

**Endpoint**: `POST /query`

**Request Body**:
```json
{
  "query": "What is quantum computing?",
  "top_k": 5,
  "include_sources": true
}
```

**Parameters**:
- `query` (string, required): The question or query
- `top_k` (integer, optional): Number of top results to retrieve (default: 5)
- `include_sources` (boolean, optional): Include source nodes in response (default: false)

**Response**:
```json
{
  "query": "What is quantum computing?",
  "response": "Quantum computing is a type of computation that harnesses the phenomena of quantum mechanics...",
  "sources": [
    {
      "node_id": "1",
      "name": "Quantum Computing",
      "relevance": 0.95
    }
  ],
  "processing_time_ms": 234
}
```

**Response Fields**:
- `query`: Echo of the input query
- `response`: Generated response
- `sources`: Retrieved source nodes (if requested)
- `processing_time_ms`: Query processing time in milliseconds

**Status Codes**:
- 200: Successful query
- 400: Invalid request
- 500: Server error

**Example**:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'
```

### 3. Root Endpoint

Get API information.

**Endpoint**: `GET /`

**Response**:
```json
{
  "message": "KG-RAG API",
  "version": "0.1.0",
  "endpoints": {
    "/health": "Health check",
    "/query": "Query the RAG system",
    "/docs": "API documentation"
  }
}
```

### 4. Documentation

Interactive API documentation (Swagger UI).

**Endpoint**: `GET /docs`

Provides interactive interface to test endpoints and view detailed documentation.

### 5. OpenAPI Schema

Get the OpenAPI specification.

**Endpoint**: `GET /openapi.json`

Returns the machine-readable OpenAPI schema.

## Request/Response Models

### QueryRequest
```python
{
  "query": str              # Required: The query string
  "top_k": int = 5          # Optional: Number of results to retrieve
  "include_sources": bool = False  # Optional: Include sources in response
}
```

### QueryResponse
```python
{
  "query": str              # Echo of input query
  "response": str           # Generated response
  "sources": [              # Retrieved sources
    {
      "node_id": str
      "name": str
      "relevance": float
    }
  ]
  "processing_time_ms": int # Processing time
}
```

### HealthResponse
```python
{
  "status": str             # "healthy" or "unhealthy"
  "message": str            # Status message
}
```

## Error Handling

### Error Response Format
```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Errors

**400 Bad Request**:
```json
{
  "detail": "Invalid query format"
}
```

**500 Internal Server Error**:
```json
{
  "detail": "An error occurred while processing your request"
}
```

## Authentication (Future)

Will implement token-based authentication:

```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "..."}'
```

## Rate Limiting (Future)

Will implement rate limiting:

```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1234567890
```

## Usage Examples

### Python Client

```python
import requests

response = requests.post(
    'http://localhost:8000/query',
    json={
        'query': 'What is the capital of France?',
        'top_k': 3
    }
)

result = response.json()
print(result['response'])
```

### JavaScript/Node.js Client

```javascript
const response = await fetch('http://localhost:8000/query', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    query: 'What is artificial intelligence?',
    top_k: 5
  })
});

const data = await response.json();
console.log(data.response);
```

### cURL

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Explain machine learning",
    "top_k": 5,
    "include_sources": true
  }'
```

## Performance Considerations

### Latency
- Typical query latency: 200-500ms
- Depends on graph size and LLM response time
- Use streaming for long responses

### Caching
- Responses are cached for identical queries
- Cache TTL: 1 hour (configurable)
- Can be disabled in config

### Batch Requests
- Batch up to 10 queries per request
- Improves throughput
- Endpoint: `POST /query/batch`

## API Versioning

Current version: **v1**

Future versions will be available at `/v2/`, `/v3/`, etc.

## WebSocket Support (Future)

Real-time streaming responses:

```javascript
const ws = new WebSocket('ws://localhost:8000/query/stream');
ws.send(JSON.stringify({query: 'Question?'}));
ws.onmessage = (event) => {
  console.log(event.data);
};
```

## Pagination (Future)

For large result sets:

```json
{
  "query": "...",
  "results": [...],
  "page": 1,
  "page_size": 10,
  "total": 100,
  "next_page_url": "/query?page=2"
}
```

## Monitoring

### Available Metrics

- Total requests: `GET /metrics/requests`
- Average latency: `GET /metrics/latency`
- Error rate: `GET /metrics/errors`
- Cache hit rate: `GET /metrics/cache`

## Best Practices

1. **Error Handling**: Implement proper error handling in client
2. **Timeouts**: Set appropriate timeouts for requests
3. **Retries**: Implement exponential backoff for retries
4. **Caching**: Cache responses in client when appropriate
5. **Batching**: Use batch requests for multiple queries
6. **Monitoring**: Monitor API performance and errors
7. **Rate Limiting**: Respect rate limits if implemented

## Troubleshooting

**Connection Refused**:
- Check if API server is running
- Verify host and port are correct
- Check firewall settings

**Timeout**:
- Increase timeout duration
- Check server load
- Optimize query complexity

**Invalid Response**:
- Check request format
- Validate JSON
- Check API version

## Support

For issues or questions:
- Check documentation: `http://localhost:8000/docs`
- Review error messages
- Check logs for details
