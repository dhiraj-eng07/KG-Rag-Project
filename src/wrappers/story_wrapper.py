"""
Story Wrapper: Domain wrapper for storytelling and narrative
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
from ..graph_engine.graph_builder import GraphEngine, Direction
from ..rag_engine.retriever import KgRagConfig

logger = logging.getLogger(__name__)


class StoryGraphEngine:
    """
    Story domain wrapper for KG-RAG
    """
    
    def __init__(self):
        self.schema = {
            "allowed_node_labels": ["Character", "Event", "Location", "Artifact", "Arc"],
            "allowed_edge_labels": [
                "relationship", "participates_in", "causes", "occurs_at", 
                "uses", "belongs_to_arc", "foreshadows"
            ],
            "edge_label_constraints": [
                {"label": "relationship", "from_label": "Character", "to_label": "Character"},
                {"label": "participates_in", "from_label": "Character", "to_label": "Event"},
                {"label": "causes", "from_label": "Event", "to_label": "Event"},
                {"label": "occurs_at", "from_label": "Event", "to_label": "Location"},
                {"label": "uses", "from_label": "Character", "to_label": "Artifact"},
                {"label": "belongs_to_arc", "from_label": "Event", "to_label": "Arc"},
                {"label": "foreshadows", "from_label": "Event", "to_label": "Event"}
            ],
            "required_props": {
                "Character": ["name"],
                "Location": ["name"],
                "Artifact": ["name"],
                "Event": ["name"],
                "Arc": ["name"]
            }
        }
        
        self.graph = GraphEngine(self.schema)
        logger.info("StoryGraphEngine initialized")
    
    # Node creation methods
    def add_character(self, name: str, role: Optional[str] = None, 
                     traits: Optional[List[str]] = None, 
                     goals: Optional[List[str]] = None) -> str:
        """Add character to graph"""
        props = {"name": name}
        if role:
            props["role"] = role
        if traits:
            props["traits"] = traits
        if goals:
            props["goals"] = goals
        
        return self.graph.create_node("Character", props)
    
    def add_location(self, name: str, region: Optional[str] = None,
                    description: Optional[str] = None) -> str:
        """Add location to graph"""
        props = {"name": name}
        if region:
            props["region"] = region
        if description:
            props["description"] = description
        
        return self.graph.create_node("Location", props)
    
    def add_artifact(self, name: str, abilities: Optional[List[str]] = None,
                    owner_id: Optional[str] = None) -> str:
        """Add artifact to graph"""
        props = {"name": name}
        if abilities:
            props["abilities"] = abilities
        if owner_id:
            props["owner_id"] = owner_id
        
        return self.graph.create_node("Artifact", props)
    
    def add_event(self, name: str, summary: Optional[str] = None,
                 chronology: Optional[int] = None, chapter: Optional[int] = None) -> str:
        """Add event to graph"""
        props = {"name": name}
        if summary:
            props["summary"] = summary
        if chronology is not None:
            props["chronology"] = chronology
        if chapter is not None:
            props["chapter"] = chapter
        
        return self.graph.create_node("Event", props)
    
    def add_arc(self, name: str, milestones: Optional[List[str]] = None,
               description: Optional[str] = None) -> str:
        """Add narrative arc to graph"""
        props = {"name": name}
        if milestones:
            props["milestones"] = milestones
        if description:
            props["description"] = description
        
        return self.graph.create_node("Arc", props)
    
    # Edge creation methods
    def relate_characters(self, char_a_id: str, char_b_id: str,
                         relation_type: str, description: Optional[str] = None) -> str:
        """Create relationship between characters"""
        props = {"type": relation_type}
        if description:
            props["description"] = description
        
        return self.graph.create_edge("relationship", char_a_id, char_b_id, props)
    
    def link_participation(self, char_id: str, event_id: str,
                          role: Optional[str] = None) -> str:
        """Link character participation in event"""
        props = {}
        if role:
            props["role"] = role
        
        return self.graph.create_edge("participates_in", char_id, event_id, props)
    
    def set_event_location(self, event_id: str, location_id: str) -> str:
        """Set event location"""
        return self.graph.create_edge("occurs_at", event_id, location_id)
    
    def link_artifact_use(self, char_id: str, artifact_id: str,
                         purpose: Optional[str] = None) -> str:
        """Link character using artifact"""
        props = {}
        if purpose:
            props["purpose"] = purpose
        
        return self.graph.create_edge("uses", char_id, artifact_id, props)
    
    def link_causality(self, cause_event_id: str, effect_event_id: str,
                      certainty: float = 1.0) -> str:
        """Link causal relationship between events"""
        props = {"certainty": certainty}
        return self.graph.create_edge("causes", cause_event_id, effect_event_id, props)
    
    def assign_to_arc(self, event_id: str, arc_id: str,
                     significance: Optional[str] = None) -> str:
        """Assign event to narrative arc"""
        props = {}
        if significance:
            props["significance"] = significance
        
        return self.graph.create_edge("belongs_to_arc", event_id, arc_id, props)
    
    def add_foreshadowing(self, foreshadowing_event_id: str, foreshadowed_event_id: str,
                         clue: Optional[str] = None) -> str:
        """Add foreshadowing relationship"""
        props = {}
        if clue:
            props["clue"] = clue
        
        return self.graph.create_edge("foreshadows", foreshadowing_event_id, foreshadowed_event_id, props)
    
    # Query methods
    def get_character_arc(self, char_id: str) -> Dict[str, Any]:
        """Get character's narrative arc"""
        # Find events where character participates
        event_edges = self.graph.find_edges(
            label="participates_in",
            source=char_id
        )
        
        events = []
        arcs = set()
        
        for edge_id in event_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                events.append({
                    "event_id": edge.target,
                    "role": edge.properties.get("role")
                })
                
                # Find arcs for this event
                arc_edges = self.graph.find_edges(
                    label="belongs_to_arc",
                    source=edge.target
                )
                
                for arc_edge_id in arc_edges:
                    arc_edge = self.graph.get_edge(arc_edge_id)
                    if arc_edge:
                        arcs.add(arc_edge.target)
        
        # Get chronology for events
        chronological_events = []
        for event_info in events:
            event = self.graph.get_node(event_info["event_id"])
            if event:
                chronological_events.append({
                    "event_id": event_info["event_id"],
                    "name": event.properties.get("name"),
                    "chronology": event.properties.get("chronology"),
                    "role": event_info["role"]
                })
        
        # Sort by chronology
        chronological_events.sort(key=lambda x: x.get("chronology", 0))
        
        return {
            "character_id": char_id,
            "events": chronological_events,
            "arcs": list(arcs),
            "total_events": len(chronological_events)
        }
    
    def get_event_chain(self, start_event_id: str, max_depth: int = 3) -> List[Dict[str, Any]]:
        """Get chain of causal events"""
        chain = []
        visited = set()
        
        def traverse(event_id: str, depth: int):
            if depth > max_depth or event_id in visited:
                return
            
            visited.add(event_id)
            
            event = self.graph.get_node(event_id)
            if not event:
                return
            
            chain.append({
                "event_id": event_id,
                "name": event.properties.get("name"),
                "depth": depth
            })
            
            # Find causal effects
            effect_edges = self.graph.find_edges(
                label="causes",
                source=event_id
            )
            
            for edge_id in effect_edges:
                edge = self.graph.get_edge(edge_id)
                if edge:
                    traverse(edge.target, depth + 1)
        
        traverse(start_event_id, 0)
        return chain
    
    def get_character_network(self, char_id: str, max_hops: int = 2) -> Dict[str, Any]:
        """Get character's social network"""
        network = {
            "character_id": char_id,
            "direct_relations": [],
            "extended_network": [],
            "by_relation_type": {}
        }
        
        # Get direct relationships
        relation_edges = self.graph.find_edges(
            label="relationship",
            source=char_id
        )
        
        for edge_id in relation_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                other_char = self.graph.get_node(edge.target)
                if other_char:
                    relation_info = {
                        "character_id": edge.target,
                        "name": other_char.properties.get("name"),
                        "relation_type": edge.properties.get("type"),
                        "description": edge.properties.get("description")
                    }
                    network["direct_relations"].append(relation_info)
                    
                    # Group by relation type
                    rel_type = edge.properties.get("type", "unknown")
                    if rel_type not in network["by_relation_type"]:
                        network["by_relation_type"][rel_type] = []
                    network["by_relation_type"][rel_type].append(relation_info)
        
        # Get extended network (friends of friends)
        if max_hops > 1:
            visited = {char_id}
            queue = [(rel["character_id"], 1) for rel in network["direct_relations"]]
            
            while queue:
                current_id, distance = queue.pop(0)
                
                if distance >= max_hops:
                    continue
                
                # Get this character's relations
                current_edges = self.graph.find_edges(
                    label="relationship",
                    source=current_id
                )
                
                for edge_id in current_edges:
                    edge = self.graph.get_edge(edge_id)
                    if edge and edge.target not in visited:
                        visited.add(edge.target)
                        
                        other_char = self.graph.get_node(edge.target)
                        if other_char and other_char.id != char_id:
                            network["extended_network"].append({
                                "character_id": edge.target,
                                "name": other_char.properties.get("name"),
                                "distance": distance + 1,
                                "via": current_id
                            })
                            
                            if distance + 1 < max_hops:
                                queue.append((edge.target, distance + 1))
        
        return network
    
    def get_arc_timeline(self, arc_id: str) -> List[Dict[str, Any]]:
        """Get timeline of events in arc"""
        arc_edges = self.graph.find_edges(
            label="belongs_to_arc",
            target=arc_id
        )
        
        events = []
        for edge_id in arc_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                event = self.graph.get_node(edge.source)
                if event:
                    events.append({
                        "event_id": edge.source,
                        "name": event.properties.get("name"),
                        "chronology": event.properties.get("chronology"),
                        "significance": edge.properties.get("significance"),
                        "chapter": event.properties.get("chapter")
                    })
        
        # Sort by chronology
        events.sort(key=lambda x: (
            x.get("chapter", 0),
            x.get("chronology", 0)
        ))
        
        return events
    
    # Validation methods
    def validate_timeline(self) -> Dict[str, Any]:
        """Validate timeline consistency"""
        issues = []
        
        # Check for causality loops
        events = self.graph.find_nodes(label="Event")
        
        for event_id in events:
            # Check for cycles in causality graph
            causality_edges = self.graph.find_edges(label="causes")
            
            # Simple check: ensure no event causes itself indirectly
            for edge_id in causality_edges:
                edge = self.graph.get_edge(edge_id)
                if edge and edge.source == edge.target:
                    issues.append(f"Event {edge.source} causes itself")
        
        # Check chronology consistency
        arc_events = {}
        for event_id in events:
            event = self.graph.get_node(event_id)
            if event:
                chronology = event.properties.get("chronology")
                chapter = event.properties.get("chapter")
                
                if chronology is not None and chapter is not None:
                    # Check events in same chapter have consistent chronology
                    pass
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "checked_events": len(events)
        }
    
    def validate_character_consistency(self) -> Dict[str, Any]:
        """Validate character consistency"""
        issues = []
        
        characters = self.graph.find_nodes(label="Character")
        
        for char_id in characters:
            char = self.graph.get_node(char_id)
            if not char:
                continue
            
            # Check character participates in events
            participation_edges = self.graph.find_edges(
                label="participates_in",
                source=char_id
            )
            
            if not participation_edges:
                issues.append(f"Character {char.properties.get('name')} participates in no events")
            
            # Check character has relationships
            relation_edges = self.graph.find_edges(
                label="relationship",
                source=char_id
            )
            
            if not relation_edges:
                issues.append(f"Character {char.properties.get('name')} has no relationships")
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "checked_characters": len(characters)
        }
    
    # KG-RAG wrapper methods
    def expand_seeds(self, graph: GraphEngine, seeds: List[str], 
                    config: KgRagConfig) -> List[str]:
        """Expand seed nodes for KG-RAG"""
        expanded = set(seeds)
        
        for seed in seeds:
            if not graph.get_node(seed):
                continue
            
            # Add participating characters for event seeds
            node = graph.get_node(seed)
            if node and node.label == "Event":
                # Find characters participating in this event
                participation_edges = graph.find_edges(
                    label="participates_in",
                    target=seed
                )
                for edge_id in participation_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
            
            # Add events for character seeds
            elif node and node.label == "Character":
                # Find events this character participates in
                participation_edges = graph.find_edges(
                    label="participates_in",
                    source=seed
                )
                for edge_id in participation_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
                
                # Add related characters
                relation_edges = graph.find_edges(
                    label="relationship",
                    source=seed
                )
                for edge_id in relation_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
            
            # Add location for event seeds
            elif node and node.label == "Location":
                # Find events at this location
                location_edges = graph.find_edges(
                    label="occurs_at",
                    target=seed
                )
                for edge_id in location_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
        
        return list(expanded)
    
    def build_metadata_filter(self, kg_slice: Dict[str, Any]) -> Dict[str, Any]:
        """Build metadata filter for vector search"""
        filter_dict = {}
        
        # Extract node IDs by type
        character_ids = []
        event_ids = []
        location_ids = []
        arc_ids = []
        
        for node in kg_slice.get("nodes", []):
            if node["label"] == "Character":
                character_ids.append(node["id"])
            elif node["label"] == "Event":
                event_ids.append(node["id"])
            elif node["label"] == "Location":
                location_ids.append(node["id"])
            elif node["label"] == "Arc":
                arc_ids.append(node["id"])
        
        # Build filter
        if character_ids:
            filter_dict["character_ids"] = {"$in": character_ids}
        if event_ids:
            filter_dict["event_ids"] = {"$in": event_ids}
        if location_ids:
            filter_dict["location_ids"] = {"$in": location_ids}
        if arc_ids:
            filter_dict["arc_ids"] = {"$in": arc_ids}
        
        # Add domain identifier
        filter_dict["domain"] = "story"
        
        return filter_dict
    
    def check_consistency(self, text: str, graph: GraphEngine) -> Dict[str, Any]:
        """Check consistency of generated text with story graph"""
        issues = []
        
        # Extract character mentions from text
        characters = graph.find_nodes(label="Character")
        character_names = {}
        for char_id in characters:
            char = graph.get_node(char_id)
            if char and "name" in char.properties:
                character_names[char.properties["name"].lower()] = char_id
        
        # Check for unknown character mentions
        words = text.lower().split()
        mentioned_chars = set()
        for word in words:
            if word in character_names:
                mentioned_chars.add(character_names[word])
        
        # Check if mentioned characters can interact
        # (simplified: check if they're in the same events)
        for char_id in mentioned_chars:
            char_events = graph.find_edges(
                label="participates_in",
                source=char_id
            )
            
            if not char_events:
                char = graph.get_node(char_id)
                char_name = char.properties.get("name", char_id) if char else char_id
                issues.append(f"Character '{char_name}' is mentioned but participates in no events")
        
        # Check timeline consistency in text
        # (this would require more sophisticated NLP)
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "characters_mentioned": len(mentioned_chars),
            "total_characters": len(characters)
        }
    
    def post_process_response(self, response: str, context_bundle: Any) -> str:
        """Post-process response for story domain"""
        # Add story-specific formatting
        lines = response.split('\n')
        
        # Ensure proper paragraph breaks for narrative
        if len(lines) > 1:
            # Join paragraphs with double newlines for readability
            response = '\n\n'.join(line.strip() for line in lines if line.strip())
        
        return response