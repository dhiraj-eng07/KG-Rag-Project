# Core Graph Engine Specification

## Overview

The Graph Engine is the core component responsible for loading, building, querying, and embedding knowledge graphs.

## Components

### 1. GraphLoader

**Purpose**: Load knowledge graphs from various data sources.

**Capabilities**:
- Load from CSV files
- Load from JSON files
- Load from databases (Neo4j)
- Support for multiple graph types (directed, undirected, multigraph)

**Methods**:
- `load_from_csv(nodes_path, edges_path, graph_type)`: Load from CSV files
- `load_from_json(path)`: Load from JSON file
- `load_from_database(connection_string)`: Load from database
- `get_graph()`: Get loaded graph
- `get_graph_stats()`: Get graph statistics

**Example**:
```python
from src.graph_engine import GraphLoader

loader = GraphLoader()
graph = loader.load_from_csv('nodes.csv', 'edges.csv')
stats = loader.get_graph_stats()
```

### 2. GraphBuilder

**Purpose**: Build knowledge graphs from raw data.

**Capabilities**:
- Add nodes with attributes
- Add edges with properties
- Build from DataFrames
- Merge graphs
- Save graphs

**Methods**:
- `add_node(node_id, label, **properties)`: Add a node
- `add_edge(source_id, target_id, relation_type, **properties)`: Add an edge
- `build_from_dataframe(nodes_df, edges_df)`: Build from DataFrames
- `merge_graphs(other_graph)`: Merge another graph
- `get_graph()`: Get built graph
- `save_graph(path)`: Save graph to file

**Example**:
```python
from src.graph_engine import GraphBuilder

builder = GraphBuilder()
builder.add_node('1', 'Entity', name='Apple')
builder.add_node('2', 'Entity', name='Orange')
builder.add_edge('1', '2', 'similar_to')
graph = builder.get_graph()
```

### 3. GraphQuery

**Purpose**: Query and traverse knowledge graphs.

**Capabilities**:
- Get node information
- Find neighbors
- Get incoming/outgoing edges
- Find paths between nodes
- Search by properties
- Get subgraphs

**Methods**:
- `get_node(node_id)`: Get node data
- `get_neighbors(node_id, depth)`: Get neighbors
- `get_incoming_edges(node_id)`: Get incoming edges
- `get_outgoing_edges(node_id)`: Get outgoing edges
- `find_path(source, target)`: Find shortest path
- `find_all_paths(source, target, max_length)`: Find all paths
- `search_by_property(property_name, property_value)`: Search nodes
- `get_subgraph(node_ids)`: Get subgraph
- `get_graph_stats()`: Get statistics

**Example**:
```python
from src.graph_engine import GraphQuery

query = GraphQuery(graph)
neighbors = query.get_neighbors('1')
path = query.find_path('1', '2')
```

### 4. NodeEmbeddings

**Purpose**: Generate and manage semantic embeddings for nodes.

**Capabilities**:
- Generate embeddings for text
- Batch embedding generation
- Embed all nodes in a graph
- Save and load embeddings
- Cache embeddings

**Methods**:
- `generate_embedding(text)`: Generate single embedding
- `generate_embeddings_batch(texts, batch_size)`: Generate multiple embeddings
- `embed_nodes(nodes)`: Embed all nodes
- `get_embedding(node_id)`: Get stored embedding
- `save_embeddings(path)`: Save embeddings to file
- `load_embeddings(path)`: Load embeddings from file

**Embedding Model**:
- Default: `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: 384
- Configurable in `config/model_config.yaml`

**Example**:
```python
from src.graph_engine import NodeEmbeddings

embeddings = NodeEmbeddings()
node_embeddings = embeddings.embed_nodes(nodes_dict)
embeddings.save_embeddings('embeddings.npz')
```

### 5. EdgeEmbeddings

**Purpose**: Generate and manage embeddings for edges.

**Capabilities**:
- Generate embeddings for edge descriptions
- Store edge embeddings
- Save and load embeddings

**Methods**:
- `generate_embedding(text)`: Generate single embedding
- `embed_edges(edges)`: Embed all edges
- `get_embedding(source, target)`: Get edge embedding
- `save_embeddings(path)`: Save to file

## Data Formats

### CSV Format

**nodes.csv**:
```
node_id,label,name,description,embedding
1,Entity,Example Entity,A sample entity,
2,Concept,Test Concept,A test concept,
```

**edges.csv**:
```
source,target,relation_type,weight,confidence
1,2,relates_to,1.0,0.9
```

### JSON Format

**ontology.json**:
```json
{
  "entities": [
    {
      "name": "Entity",
      "description": "Base entity class",
      "properties": ["id", "name", "description"]
    }
  ],
  "relations": [
    {
      "name": "relates_to",
      "description": "Generic relation",
      "domain": "Entity",
      "range": "Entity"
    }
  ],
  "constraints": []
}
```

## Configuration

Graph engine configuration in `config/config.yaml`:

```yaml
graph_engine:
  type: "networkx"          # networkx, neo4j
  persist: true
  data_path: "data/kg/"

embeddings:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  dimension: 384
  batch_size: 32
  use_cache: true
```

## Performance Characteristics

### Load Time
- CSV loading: O(V + E) where V = vertices, E = edges
- JSON loading: O(V + E)
- Database loading: Depends on network latency

### Query Time
- Single node lookup: O(1)
- Neighbors retrieval: O(V)
- Path finding: O(V + E)
- Shortest path: O(V + E) using Dijkstra

### Memory Usage
- Graph storage: O(V + E)
- Embeddings storage: O(V * D) where D = embedding dimension

## Best Practices

1. **Batch Operations**: Process multiple operations together
2. **Caching**: Cache frequently accessed data
3. **Index Creation**: Create indexes for common queries
4. **Graph Validation**: Validate graph structure before use
5. **Embedding Management**: Cache and reuse embeddings

## Extension Points

1. Implement custom graph loaders
2. Add alternative embedding models
3. Extend with graph algorithms
4. Create specialized query types
5. Add graph visualization capabilities

## Error Handling

Common errors and handling:

1. **FileNotFoundError**: Check data paths
2. **ValueError**: Validate data format
3. **NetworkXError**: Check graph structure
4. **OutOfMemory**: Process in batches

## Testing

Test coverage for:
- Loading from different sources
- Graph construction
- Query operations
- Embedding generation
- Graph statistics
