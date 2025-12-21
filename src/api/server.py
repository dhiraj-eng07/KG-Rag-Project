"""
FastAPI server for KG-RAG
"""

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import uvicorn
from typing import Optional, Dict, Any, List
import logging
from pathlib import Path
import yaml
import os

from ..graph_engine.graph_builder import GraphEngine
from ..rag_engine.retriever import KGRAGEngine, RagQuery
from ..rag_engine.generator import ResponseGenerator
from ..wrappers.story_wrapper import StoryGraphEngine
from ..wrappers.scientific_wrapper import ScientificKG
from ..wrappers.workflow_wrapper import WorkflowGraphEngine
from ..utils.logger import setup_logger

# Set up logging
logger = setup_logger("kg_rag_api")

# Create FastAPI app
app = FastAPI(
    title="KG-RAG API",
    description="Knowledge Graph Augmented Retrieval-Augmented Generation API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Global instances (initialized on startup)
graph_engine: Optional[GraphEngine] = None
kg_rag_engine: Optional[KGRAGEngine] = None
response_generator: Optional[ResponseGenerator] = None
wrappers: Dict[str, Any] = {}


def load_config() -> Dict[str, Any]:
    """Load API configuration"""
    config_path = Path("config/config.yaml")
    
    if not config_path.exists():
        logger.warning("Config file not found, using defaults")
        return {}
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return {}


async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify API token"""
    # In production, implement proper token validation
    # For now, accept any token or check environment variable
    expected_token = os.getenv("API_TOKEN")
    
    if expected_token and credentials.credentials != expected_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return credentials.credentials


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global graph_engine, kg_rag_engine, response_generator, wrappers
    
    logger.info("Starting KG-RAG API server...")
    
    # Load configuration
    config = load_config()
    
    # Initialize graph engine
    graph_engine = GraphEngine()
    logger.info("GraphEngine initialized")
    
    # Initialize KG-RAG engine
    kg_rag_engine = KGRAGEngine()
    logger.info("KG-RAG Engine initialized")
    
    # Initialize response generator
    response_generator = ResponseGenerator(kg_rag_engine)
    logger.info("Response Generator initialized")
    
    # Initialize wrappers
    wrappers = {
        "story": StoryGraphEngine(),
        "scientific": ScientificKG(),
        "workflow": WorkflowGraphEngine()
    }
    logger.info(f"Initialized {len(wrappers)} domain wrappers")
    
    logger.info("KG-RAG API server started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down KG-RAG API server...")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "KG-RAG API",
        "version": "0.1.0",
        "status": "running",
        "endpoints": [
            "/docs - API documentation",
            "/health - Health check",
            "/graph - Graph operations",
            "/rag - RAG operations",
            "/query - Query endpoint"
        ]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": "TODO: add timestamp",
        "components": {
            "graph_engine": graph_engine is not None,
            "kg_rag_engine": kg_rag_engine is not None,
            "response_generator": response_generator is not None,
            "wrappers": len(wrappers) > 0
        }
    }


@app.get("/config")
async def get_config():
    """Get current configuration"""
    config = load_config()
    return {
        "config": config,
        "environment": {
            "python_version": "TODO: add version",
            "platform": "TODO: add platform"
        }
    }


if __name__ == "__main__":
    # Run server
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )