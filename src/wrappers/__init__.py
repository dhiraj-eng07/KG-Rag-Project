"""
Domain Wrappers: Specialized layers for different domains
"""

from src.wrappers.story_wrapper import StoryGraphEngine
from src.wrappers.scientific_wrapper import ScientificKG
from src.wrappers.workflow_wrapper import WorkflowGraphEngine

__all__ = [
    "StoryGraphEngine",
    "ScientificKG", 
    "WorkflowGraphEngine",
]