# KG-RAG: Knowledge Graph Retrieval Augmented Generation

A comprehensive system for integrating Knowledge Graphs with Retrieval Augmented Generation (RAG) to enable intelligent context-aware responses.

## Features

- **Knowledge Graph Engine**: Load, build, and query knowledge graphs
- **RAG Pipeline**: Advanced retrieval augmented generation system
- **Multiple Wrappers**: Support for scientific, story, and workflow contexts
- **Embedding Support**: Node and edge embeddings for semantic search
- **API Interface**: RESTful API for easy integration
- **Jupyter Notebooks**: Exploration and testing notebooks

## Project Structure

See the [architecture documentation](docs/architecture.md) for detailed information.

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

All configuration is managed through `config/config.yaml`. See `config/model_config.yaml` for model-specific settings.

## Usage

### Python API

```python
from src.rag_engine import RAGEngine
from src.graph_engine import GraphEngine

# Initialize engines
kg_engine = GraphEngine(config_path='config/config.yaml')
rag_engine = RAGEngine(kg_engine)

# Query the system
response = rag_engine.generate(query="Your question here")
```

### API Server

```bash
python -m src.api.server
```

## Documentation

- [Architecture](docs/architecture.md)
- [KG-RAG Specification](docs/KG-RAG-specification.md)
- [Core Graph Engine](docs/Core-Graph-Engine-spec.md)
- [RAG Engine](docs/RAG-Engine-spec.md)
- [Workflow](docs/Workflow-spec.md)
- [API Documentation](docs/API-docs.md)

## Testing

```bash
pytest tests/
```

## License

See [LICENSE](LICENSE) file for details.