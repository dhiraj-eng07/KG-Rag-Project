"""
API: FastAPI server for KG-RAG
"""

from src.api.server import app
from src.api.routes import router

__all__ = ["app", "router"]