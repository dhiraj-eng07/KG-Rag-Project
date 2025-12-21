"""
Workflow Wrapper: Domain wrapper for workflow and orchestration DAGs
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
from ..graph_engine.graph_builder import GraphEngine
from ..rag_engine.retriever import KgRagConfig

logger = logging.getLogger(__name__)


class WorkflowGraphEngine:
    """
    Workflow domain wrapper for KG-RAG
    """
    
    def __init__(self):
        self.schema = {
            "allowed_node_labels": ["Task", "DataAsset", "Schedule", "Condition"],
            "allowed_edge_labels": ["depends_on", "produces", "consumes", "triggers", "enables"],
            "edge_label_constraints": [
                {"label": "depends_on", "from_label": "Task", "to_label": "Task"},
                {"label": "produces", "from_label": "Task", "to_label": "DataAsset"},
                {"label": "consumes", "from_label": "Task", "to_label": "DataAsset"},
                {"label": "triggers", "from_label": "Schedule", "to_label": "Task"},
                {"label": "enables", "from_label": "Condition", "to_label": "Task"}
            ],
            "required_props": {
                "Task": ["name"],
                "DataAsset": ["name"],
                "Schedule": ["pattern"],
                "Condition": ["expression"]
            }
        }
        
        self.graph = GraphEngine(self.schema)
        logger.info("WorkflowGraphEngine initialized")
    
    # Node creation methods
    def add_task(self, name: str, description: Optional[str] = None,
                runtime: Optional[str] = None, owner: Optional[str] = None) -> str:
        """Add task to workflow"""
        props = {"name": name}
        if description:
            props["description"] = description
        if runtime:
            props["runtime"] = runtime
        if owner:
            props["owner"] = owner
        
        return self.graph.create_node("Task", props)
    
    def add_data_asset(self, name: str, format: Optional[str] = None,
                      size_mb: Optional[float] = None, location: Optional[str] = None) -> str:
        """Add data asset to workflow"""
        props = {"name": name}
        if format:
            props["format"] = format
        if size_mb is not None:
            props["size_mb"] = size_mb
        if location:
            props["location"] = location
        
        return self.graph.create_node("DataAsset", props)
    
    def add_schedule(self, pattern: str, timezone: Optional[str] = None,
                    description: Optional[str] = None) -> str:
        """Add schedule to workflow"""
        props = {"pattern": pattern}
        if timezone:
            props["timezone"] = timezone
        if description:
            props["description"] = description
        
        return self.graph.create_node("Schedule", props)
    
    def add_condition(self, expression: str, description: Optional[str] = None) -> str:
        """Add condition to workflow"""
        props = {"expression": expression}
        if description:
            props["description"] = description
        
        return self.graph.create_node("Condition", props)
    
    # Edge creation methods
    def add_dependency(self, task_id: str, depends_on_id: str,
                      condition: Optional[str] = None) -> str:
        """Add task dependency"""
        props = {}
        if condition:
            props["condition"] = condition
        
        return self.graph.create_edge("depends_on", task_id, depends_on_id, props)
    
    def add_production(self, task_id: str, data_asset_id: str,
                      output_type: Optional[str] = None) -> str:
        """Add task produces data asset"""
        props = {}
        if output_type:
            props["output_type"] = output_type
        
        return self.graph.create_edge("produces", task_id, data_asset_id, props)
    
    def add_consumption(self, task_id: str, data_asset_id: str,
                       input_type: Optional[str] = None) -> str:
        """Add task consumes data asset"""
        props = {}
        if input_type:
            props["input_type"] = input_type
        
        return self.graph.create_edge("consumes", task_id, data_asset_id, props)
    
    def add_trigger(self, schedule_id: str, task_id: str,
                   delay: Optional[int] = None) -> str:
        """Add schedule triggers task"""
        props = {}
        if delay is not None:
            props["delay"] = delay
        
        return self.graph.create_edge("triggers", schedule_id, task_id, props)
    
    def add_condition_link(self, condition_id: str, task_id: str,
                          priority: Optional[int] = None) -> str:
        """Add condition enables task"""
        props = {}
        if priority is not None:
            props["priority"] = priority
        
        return self.graph.create_edge("enables", condition_id, task_id, props)
    
    # Query methods
    def get_task_dependencies(self, task_id: str) -> Dict[str, Any]:
        """Get task dependencies"""
        dependencies = {
            "task_id": task_id,
            "upstream": [],
            "downstream": [],
            "data_inputs": [],
            "data_outputs": []
        }
        
        task = self.graph.get_node(task_id)
        if task:
            dependencies["task_name"] = task.properties.get("name")
            dependencies["description"] = task.properties.get("description")
        
        # Find upstream dependencies (tasks this depends on)
        upstream_edges = self.graph.find_edges(
            label="depends_on",
            source=task_id
        )
        
        for edge_id in upstream_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                upstream_task = self.graph.get_node(edge.target)
                if upstream_task:
                    dependencies["upstream"].append({
                        "task_id": edge.target,
                        "name": upstream_task.properties.get("name"),
                        "condition": edge.properties.get("condition")
                    })
        
        # Find downstream dependencies (tasks that depend on this)
        downstream_edges = self.graph.find_edges(
            label="depends_on",
            target=task_id
        )
        
        for edge_id in downstream_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                downstream_task = self.graph.get_node(edge.source)
                if downstream_task:
                    dependencies["downstream"].append({
                        "task_id": edge.source,
                        "name": downstream_task.properties.get("name"),
                        "condition": edge.properties.get("condition")
                    })
        
        # Find data inputs (consumes)
        input_edges = self.graph.find_edges(
            label="consumes",
            source=task_id
        )
        
        for edge_id in input_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                data_asset = self.graph.get_node(edge.target)
                if data_asset:
                    dependencies["data_inputs"].append({
                        "data_id": edge.target,
                        "name": data_asset.properties.get("name"),
                        "input_type": edge.properties.get("input_type")
                    })
        
        # Find data outputs (produces)
        output_edges = self.graph.find_edges(
            label="produces",
            source=task_id
        )
        
        for edge_id in output_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                data_asset = self.graph.get_node(edge.target)
                if data_asset:
                    dependencies["data_outputs"].append({
                        "data_id": edge.target,
                        "name": data_asset.properties.get("name"),
                        "output_type": edge.properties.get("output_type")
                    })
        
        return dependencies
    
    def get_execution_order(self) -> List[Dict[str, Any]]:
        """Get topological execution order of tasks"""
        # Find all tasks
        tasks = self.graph.find_nodes(label="Task")
        
        # Build adjacency list for dependencies
        adj = {task_id: [] for task_id in tasks}
        in_degree = {task_id: 0 for task_id in tasks}
        
        for task_id in tasks:
            # Find dependencies
            dep_edges = self.graph.find_edges(
                label="depends_on",
                source=task_id
            )
            
            for edge_id in dep_edges:
                edge = self.graph.get_edge(edge_id)
                if edge and edge.target in adj:
                    adj[edge.target].append(task_id)
                    in_degree[task_id] += 1
        
        # Topological sort (Kahn's algorithm)
        execution_order = []
        queue = [task_id for task_id in tasks if in_degree[task_id] == 0]
        
        while queue:
            current = queue.pop(0)
            execution_order.append(current)
            
            for neighbor in adj[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # Format result with task info
        formatted_order = []
        for task_id in execution_order:
            task = self.graph.get_node(task_id)
            if task:
                formatted_order.append({
                    "task_id": task_id,
                    "name": task.properties.get("name"),
                    "description": task.properties.get("description")
                })
        
        # Check for cycles
        if len(execution_order) != len(tasks):
            logger.warning(f"Possible cycle detected: {len(tasks) - len(execution_order)} tasks not in order")
        
        return formatted_order
    
    def get_data_lineage(self, data_id: str) -> Dict[str, Any]:
        """Get data lineage (producers and consumers)"""
        lineage = {
            "data_id": data_id,
            "producers": [],
            "consumers": [],
            "upstream_data": [],
            "downstream_data": []
        }
        
        data_asset = self.graph.get_node(data_id)
        if data_asset:
            lineage["data_name"] = data_asset.properties.get("name")
            lineage["format"] = data_asset.properties.get("format")
            lineage["location"] = data_asset.properties.get("location")
        
        # Find producers (tasks that produce this data)
        producer_edges = self.graph.find_edges(
            label="produces",
            target=data_id
        )
        
        for edge_id in producer_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                producer_task = self.graph.get_node(edge.source)
                if producer_task:
                    lineage["producers"].append({
                        "task_id": edge.source,
                        "name": producer_task.properties.get("name"),
                        "output_type": edge.properties.get("output_type")
                    })
        
        # Find consumers (tasks that consume this data)
        consumer_edges = self.graph.find_edges(
            label="consumes",
            target=data_id
        )
        
        for edge_id in consumer_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                consumer_task = self.graph.get_node(edge.source)
                if consumer_task:
                    lineage["consumers"].append({
                        "task_id": edge.source,
                        "name": consumer_task.properties.get("name"),
                        "input_type": edge.properties.get("input_type")
                    })
        
        return lineage
    
    def get_scheduled_tasks(self) -> List[Dict[str, Any]]:
        """Get all scheduled tasks"""
        scheduled_tasks = []
        
        # Find all schedules
        schedules = self.graph.find_nodes(label="Schedule")
        
        for schedule_id in schedules:
            schedule = self.graph.get_node(schedule_id)
            if not schedule:
                continue
            
            # Find triggered tasks
            trigger_edges = self.graph.find_edges(
                label="triggers",
                source=schedule_id
            )
            
            for edge_id in trigger_edges:
                edge = self.graph.get_edge(edge_id)
                if edge:
                    task = self.graph.get_node(edge.target)
                    if task:
                        scheduled_tasks.append({
                            "schedule_id": schedule_id,
                            "schedule_pattern": schedule.properties.get("pattern"),
                            "timezone": schedule.properties.get("timezone"),
                            "task_id": edge.target,
                            "task_name": task.properties.get("name"),
                            "delay": edge.properties.get("delay")
                        })
        
        return scheduled_tasks
    
    # Validation methods
    def validate_dag(self) -> Dict[str, Any]:
        """Validate workflow is a DAG (no cycles)"""
        issues = []
        
        # Get execution order
        execution_order = self.get_execution_order()
        all_tasks = self.graph.find_nodes(label="Task")
        
        if len(execution_order) != len(all_tasks):
            issues.append(f"Workflow contains cycles: {len(all_tasks) - len(execution_order)} tasks not in execution order")
        
        # Check for data flow issues
        data_assets = self.graph.find_nodes(label="DataAsset")
        
        for data_id in data_assets:
            lineage = self.get_data_lineage(data_id)
            
            # Check data has at least one producer or consumer
            if not lineage["producers"] and not lineage["consumers"]:
                data = self.graph.get_node(data_id)
                data_name = data.properties.get("name", data_id) if data else data_id
                issues.append(f"Data asset '{data_name}' has no producers or consumers")
            
            # Check circular data dependencies
            # (data produced by task that consumes it)
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "tasks_in_order": len(execution_order),
            "total_tasks": len(all_tasks)
        }
    
    def validate_data_flow(self) -> Dict[str, Any]:
        """Validate data flow consistency"""
        issues = []
        
        tasks = self.graph.find_nodes(label="Task")
        
        for task_id in tasks:
            deps = self.get_task_dependencies(task_id)
            task = self.graph.get_node(task_id)
            task_name = task.properties.get("name", task_id) if task else task_id
            
            # Check task has inputs (consumes) or is start task
            if not deps["data_inputs"] and deps["upstream"]:
                issues.append(f"Task '{task_name}' has upstream dependencies but no data inputs")
            
            # Check task has outputs (produces) or is end task
            if not deps["data_outputs"] and deps["downstream"]:
                issues.append(f"Task '{task_name}' has downstream dependencies but no data outputs")
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "checked_tasks": len(tasks)
        }
    
    # KG-RAG wrapper methods
    def expand_seeds(self, graph: GraphEngine, seeds: List[str],
                    config: KgRagConfig) -> List[str]:
        """Expand seed nodes for KG-RAG"""
        expanded = set(seeds)
        
        for seed in seeds:
            if not graph.get_node(seed):
                continue
            
            node = graph.get_node(seed)
            if not node:
                continue
            
            if node.label == "Task":
                # Find upstream and downstream tasks
                upstream_edges = graph.find_edges(
                    label="depends_on",
                    source=seed
                )
                for edge_id in upstream_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
                
                downstream_edges = graph.find_edges(
                    label="depends_on",
                    target=seed
                )
                for edge_id in downstream_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
                
                # Find data inputs and outputs
                input_edges = graph.find_edges(
                    label="consumes",
                    source=seed
                )
                for edge_id in input_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
                
                output_edges = graph.find_edges(
                    label="produces",
                    source=seed
                )
                for edge_id in output_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
            
            elif node.label == "DataAsset":
                # Find producer and consumer tasks
                producer_edges = graph.find_edges(
                    label="produces",
                    target=seed
                )
                for edge_id in producer_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
                
                consumer_edges = graph.find_edges(
                    label="consumes",
                    target=seed
                )
                for edge_id in consumer_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
        
        return list(expanded)
    
    def build_metadata_filter(self, kg_slice: Dict[str, Any]) -> Dict[str, Any]:
        """Build metadata filter for vector search"""
        filter_dict = {}
        
        # Extract node IDs by type
        task_ids = []
        data_asset_ids = []
        schedule_ids = []
        condition_ids = []
        
        for node in kg_slice.get("nodes", []):
            if node["label"] == "Task":
                task_ids.append(node["id"])
            elif node["label"] == "DataAsset":
                data_asset_ids.append(node["id"])
            elif node["label"] == "Schedule":
                schedule_ids.append(node["id"])
            elif node["label"] == "Condition":
                condition_ids.append(node["id"])
        
        # Build filter
        if task_ids:
            filter_dict["task_ids"] = {"$in": task_ids}
        if data_asset_ids:
            filter_dict["data_asset_ids"] = {"$in": data_asset_ids}
        if schedule_ids:
            filter_dict["schedule_ids"] = {"$in": schedule_ids}
        if condition_ids:
            filter_dict["condition_ids"] = {"$in": condition_ids}
        
        # Add domain identifier
        filter_dict["domain"] = "workflow"
        
        return filter_dict
    
    def check_consistency(self, text: str, graph: GraphEngine) -> Dict[str, Any]:
        """Check consistency of generated text with workflow graph"""
        issues = []
        
        # Validate DAG structure
        dag_validation = self.validate_dag()
        if not dag_validation["ok"]:
            issues.extend(dag_validation["issues"])
        
        # Validate data flow
        data_flow_validation = self.validate_data_flow()
        if not data_flow_validation["ok"]:
            issues.extend(data_flow_validation["issues"])
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "dag_valid": dag_validation["ok"],
            "data_flow_valid": data_flow_validation["ok"]
        }
    
    def post_process_response(self, response: str, context_bundle: Any) -> str:
        """Post-process response for workflow domain"""
        # Format workflow-specific response
        
        lines = response.split('\n')
        formatted_lines = []
        
        for line in lines:
            stripped = line.strip()
            if stripped:
                # Ensure workflow terminology
                if 'task' in stripped.lower() and '->' in stripped:
                    # Format as workflow step
                    formatted_lines.append(f"🔧 {stripped}")
                elif 'data' in stripped.lower() or 'asset' in stripped.lower():
                    # Format as data reference
                    formatted_lines.append(f"📊 {stripped}")
                elif 'schedule' in stripped.lower() or 'trigger' in stripped.lower():
                    # Format as schedule reference
                    formatted_lines.append(f"⏰ {stripped}")
                else:
                    formatted_lines.append(stripped)
        
        response = '\n'.join(formatted_lines)
        
        return response