# Knowledge Graph Data

This directory contains data files for the knowledge graph system.

## Structure

- **raw/**: Original, unprocessed data files
- **processed/**: Cleaned and processed data ready for KG building
- **kg/**: Knowledge graph files including nodes, edges, and ontology

## Files

### Knowledge Graph (kg/)

- `nodes.csv`: Entity nodes with properties
- `edges.csv`: Relations between entities
- `ontology.json`: Ontology definition and schema

## Format

### nodes.csv
```
node_id,label,name,description,properties
```

### edges.csv
```
source,target,relation_type,weight,properties
```

### ontology.json
```json
{
  "entities": [...],
  "relations": [...],
  "constraints": [...]
}
```
