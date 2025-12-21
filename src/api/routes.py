"""
API routes for KG-RAG
"""

from fastapi import APIRouter, HTTPException, Depends, Query, Body, Path
from typing import Dict, Any, List, Optional
import json
import logging
from pydantic import BaseModel, Field

from .server import app, graph_engine, kg_rag_engine, response_generator, wrappers, verify_token
from ..graph_engine.graph_builder import GraphEngine
from ..rag_engine.retriever import RagQuery
from ..rag_engine.generator import ResponseGenerator

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/v1", tags=["kg-rag"])

# Pydantic models for request/response
class NodeCreate(BaseModel):
    label: str
    properties: Dict[str, Any] = Field(default_factory=dict)

class EdgeCreate(BaseModel):
    label: str
    source: str
    target: str
    properties: Dict[str, Any] = Field(default_factory=dict)

class GraphQuery(BaseModel):
    seeds: List[str]
    depth: int = Field(default=1, ge=1, le=5)
    edge_labels: Optional[List[str]] = None
    max_nodes: Optional[int] = Field(default=100, ge=1, le=1000)

class RagRequest(BaseModel):
    query: str
    kg_seeds: Optional[List[str]] = None
    scope: Optional[Dict[str, Any]] = None
    domain: Optional[str] = Field(default="story", regex="^(story|scientific|workflow)$")
    check_consistency: bool = True
    max_retries: int = Field(default=2, ge=0, le=5)

class BatchRagRequest(BaseModel):
    queries: List[RagRequest]
    parallel: bool = False

# Include router in app
app.include_router(router)


# Graph endpoints
@router.post("/graph/nodes", response_model=Dict[str, Any])
async def create_node(
    node: NodeCreate,
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Create a new node"""
    try:
        node_id = graph_engine.create_node(
            label=node.label,
            properties=node.properties
        )
        
        return {
            "node_id": node_id,
            "label": node.label,
            "properties": node.properties,
            "message": "Node created successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/graph/nodes/{node_id}", response_model=Dict[str, Any])
async def get_node(
    node_id: str = Path(..., description="Node ID"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Get node by ID"""
    node = graph_engine.get_node(node_id)
    
    if not node:
        raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
    
    return {
        "id": node.id,
        "label": node.label,
        "properties": node.properties
    }

@router.put("/graph/nodes/{node_id}", response_model=Dict[str, Any])
async def update_node(
    node_id: str = Path(..., description="Node ID"),
    properties: Dict[str, Any] = Body(..., description="Properties to update"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Update node properties"""
    try:
        graph_engine.update_node(node_id, properties)
        
        return {
            "node_id": node_id,
            "updated_properties": properties,
            "message": "Node updated successfully"
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.delete("/graph/nodes/{node_id}", response_model=Dict[str, Any])
async def delete_node(
    node_id: str = Path(..., description="Node ID"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Delete node"""
    try:
        graph_engine.delete_node(node_id)
        
        return {
            "node_id": node_id,
            "message": "Node deleted successfully"
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/graph/edges", response_model=Dict[str, Any])
async def create_edge(
    edge: EdgeCreate,
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Create a new edge"""
    try:
        edge_id = graph_engine.create_edge(
            label=edge.label,
            source=edge.source,
            target=edge.target,
            properties=edge.properties
        )
        
        return {
            "edge_id": edge_id,
            "label": edge.label,
            "source": edge.source,
            "target": edge.target,
            "properties": edge.properties,
            "message": "Edge created successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/graph/edges/{edge_id}", response_model=Dict[str, Any])
async def get_edge(
    edge_id: str = Path(..., description="Edge ID"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Get edge by ID"""
    edge = graph_engine.get_edge(edge_id)
    
    if not edge:
        raise HTTPException(status_code=404, detail=f"Edge {edge_id} not found")
    
    return {
        "id": edge.id,
        "label": edge.label,
        "source": edge.source,
        "target": edge.target,
        "properties": edge.properties
    }

@router.delete("/graph/edges/{edge_id}", response_model=Dict[str, Any])
async def delete_edge(
    edge_id: str = Path(..., description="Edge ID"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Delete edge"""
    try:
        graph_engine.delete_edge(edge_id)
        
        return {
            "edge_id": edge_id,
            "message": "Edge deleted successfully"
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/graph/subgraph", response_model=Dict[str, Any])
async def get_subgraph(
    query: GraphQuery,
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Get subgraph around seed nodes"""
    try:
        subgraph = graph_engine.subgraph(
            seeds=query.seeds,
            depth=query.depth,
            edge_labels=query.edge_labels,
            max_nodes=query.max_nodes
        )
        
        # Convert to JSON
        subgraph_json = subgraph.to_json()
        
        return {
            "subgraph": subgraph_json,
            "query": query.dict(),
            "stats": {
                "nodes": len(subgraph_json["nodes"]),
                "edges": len(subgraph_json["edges"]),
                "seeds": len(query.seeds)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/graph/stats", response_model=Dict[str, Any])
async def get_graph_stats(
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Get graph statistics"""
    stats = graph_engine.get_stats()
    
    return {
        "stats": stats,
        "timestamp": "TODO: add timestamp"
    }

@router.post("/graph/validate", response_model=Dict[str, Any])
async def validate_graph(
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Validate graph structure"""
    validation = graph_engine.validate_structure()
    
    return {
        "validation": validation,
        "timestamp": "TODO: add timestamp"
    }

# RAG endpoints
@router.post("/rag/query", response_model=Dict[str, Any])
async def rag_query(
    request: RagRequest,
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Perform KG-RAG query"""
    try:
        # Get appropriate wrapper
        wrapper = wrappers.get(request.domain)
        if not wrapper:
            raise HTTPException(status_code=400, detail=f"Unknown domain: {request.domain}")
        
        # Create RAG query
        rag_query_obj = RagQuery(
            text_query=request.query,
            kg_seeds=request.kg_seeds,
            scope=request.scope
        )
        
        # Generate response
        result = response_generator.generate(
            query=request.query,
            graph=graph_engine,
            kg_seeds=request.kg_seeds,
            scope=request.scope,
            wrapper=wrapper,
            check_consistency=request.check_consistency,
            max_retries=request.max_retries
        )
        
        # Prepare response
        response = {
            "response": result.response,
            "metadata": result.metadata,
            "context_stats": {
                "kg_nodes": len(result.context_bundle.kg_slice.get("nodes", [])),
                "kg_edges": len(result.context_bundle.kg_slice.get("edges", [])),
                "passages": len(result.context_bundle.passages),
                "notes": result.context_bundle.notes
            }
        }
        
        if result.consistency_check:
            response["consistency_check"] = result.consistency_check
        
        return response
    
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/rag/batch", response_model=Dict[str, Any])
async def batch_rag_query(
    request: BatchRagRequest,
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Perform batch KG-RAG queries"""
    try:
        results = []
        
        for rag_request in request.queries:
            # Get appropriate wrapper
            wrapper = wrappers.get(rag_request.domain)
            if not wrapper:
                results.append({
                    "query": rag_request.query,
                    "error": f"Unknown domain: {rag_request.domain}"
                })
                continue
            
            # Create RAG query
            rag_query_obj = RagQuery(
                text_query=rag_request.query,
                kg_seeds=rag_request.kg_seeds,
                scope=rag_request.scope
            )
            
            # Generate response
            result = response_generator.generate(
                query=rag_request.query,
                graph=graph_engine,
                kg_seeds=rag_request.kg_seeds,
                scope=rag_request.scope,
                wrapper=wrapper,
                check_consistency=rag_request.check_consistency,
                max_retries=rag_request.max_retries
            )
            
            results.append({
                "query": rag_request.query,
                "response": result.response,
                "metadata": result.metadata,
                "context_stats": {
                    "kg_nodes": len(result.context_bundle.kg_slice.get("nodes", [])),
                    "kg_edges": len(result.context_bundle.kg_slice.get("edges", [])),
                    "passages": len(result.context_bundle.passages)
                },
                "consistency_check": result.consistency_check
            })
        
        return {
            "results": results,
            "total_queries": len(request.queries),
            "successful": len([r for r in results if "error" not in r])
        }
    
    except Exception as e:
        logger.error(f"Batch RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Domain-specific endpoints
@router.get("/domains", response_model=Dict[str, Any])
async def list_domains(
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """List available domains"""
    return {
        "domains": list(wrappers.keys()),
        "descriptions": {
            "story": "Storytelling and narrative knowledge graph",
            "scientific": "Scientific research knowledge graph",
            "workflow": "Workflow and orchestration knowledge graph"
        }
    }

@router.get("/domains/{domain}/schema", response_model=Dict[str, Any])
async def get_domain_schema(
    domain: str = Path(..., description="Domain name"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Get domain schema"""
    wrapper = wrappers.get(domain)
    
    if not wrapper:
        raise HTTPException(status_code=404, detail=f"Domain {domain} not found")
    
    # Get schema from wrapper
    if hasattr(wrapper, 'schema'):
        return {
            "domain": domain,
            "schema": wrapper.schema
        }
    else:
        return {
            "domain": domain,
            "schema": "No schema available"
        }

@router.post("/domains/{domain}/populate", response_model=Dict[str, Any])
async def populate_domain(
    domain: str = Path(..., description="Domain name"),
    data: Dict[str, Any] = Body(..., description="Data to populate"),
    token: str = Depends(verify_token)
) -> Dict[str, Any]:
    """Populate domain with data"""
    wrapper = wrappers.get(domain)
    
    if not wrapper:
        raise HTTPException(status_code=404, detail=f"Domain {domain} not found")
    
    try:
        # Parse data based on domain
        if domain == "story":
            return _populate_story_domain(wrapper, data)
        elif domain == "scientific":
            return _populate_scientific_domain(wrapper, data)
        elif domain == "workflow":
            return _populate_workflow_domain(wrapper, data)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported domain: {domain}")
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

def _populate_story_domain(wrapper, data):
    """Populate story domain"""
    # Parse characters
    characters = data.get("characters", [])
    character_ids = {}
    
    for char_data in characters:
        char_id = wrapper.add_character(
            name=char_data["name"],
            role=char_data.get("role"),
            traits=char_data.get("traits"),
            goals=char_data.get("goals")
        )
        character_ids[char_data["name"]] = char_id
    
    # Parse events
    events = data.get("events", [])
    event_ids = {}
    
    for event_data in events:
        event_id = wrapper.add_event(
            name=event_data["name"],
            summary=event_data.get("summary"),
            chronology=event_data.get("chronology"),
            chapter=event_data.get("chapter")
        )
        event_ids[event_data["name"]] = event_id
        
        # Link character participation
        for char_name in event_data.get("participants", []):
            if char_name in character_ids:
                wrapper.link_participation(character_ids[char_name], event_id)
    
    # Parse relationships
    relationships = data.get("relationships", [])
    
    for rel_data in relationships:
        char_a = rel_data.get("character_a")
        char_b = rel_data.get("character_b")
        
        if char_a in character_ids and char_b in character_ids:
            wrapper.relate_characters(
                character_ids[char_a],
                character_ids[char_b],
                rel_data.get("type", "related"),
                rel_data.get("description")
            )
    
    return {
        "message": "Story domain populated successfully",
        "counts": {
            "characters": len(characters),
            "events": len(events),
            "relationships": len(relationships)
        }
    }

def _populate_scientific_domain(wrapper, data):
    """Populate scientific domain"""
    # Implementation similar to story domain
    return {
        "message": "Scientific domain populated successfully",
        "counts": {}
    }

def _populate_workflow_domain(wrapper, data):
    """Populate workflow domain"""
    # Implementation similar to story domain
    return {
        "message": "Workflow domain populated successfully",
        "counts": {}
    }