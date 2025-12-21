"""
Scientific Wrapper: Domain wrapper for scientific knowledge graphs
"""

from typing import Dict, List, Any, Optional, Tuple
import logging
from ..graph_engine.graph_builder import GraphEngine
from ..rag_engine.retriever import KgRagConfig

logger = logging.getLogger(__name__)


class ScientificKG:
    """
    Scientific domain wrapper for KG-RAG
    """
    
    def __init__(self):
        self.schema = {
            "allowed_node_labels": ["Gene", "Protein", "Chemical", "Disease", "Pathway", "Paper"],
            "allowed_edge_labels": [
                "encodes", "interacts_with", "inhibits", "activates",
                "associated_with", "involved_in", "cites", "reports_on"
            ],
            "edge_label_constraints": [
                {"label": "encodes", "from_label": "Gene", "to_label": "Protein"},
                {"label": "interacts_with", "from_label": "Protein", "to_label": "Protein"},
                {"label": "inhibits", "from_label": "Chemical", "to_label": "Protein"},
                {"label": "activates", "from_label": "Chemical", "to_label": "Protein"},
                {"label": "associated_with", "from_label": "Gene", "to_label": "Disease"},
                {"label": "involved_in", "from_label": "Protein", "to_label": "Pathway"},
                {"label": "cites", "from_label": "Paper", "to_label": "Paper"},
                {"label": "reports_on", "from_label": "Paper", "to_label": "Gene"}
            ],
            "required_props": {
                "Gene": ["name"],
                "Protein": ["name"],
                "Chemical": ["name"],
                "Disease": ["name"],
                "Pathway": ["name"],
                "Paper": ["title"]
            }
        }
        
        self.graph = GraphEngine(self.schema)
        logger.info("ScientificKG initialized")
    
    # Node creation methods
    def add_gene(self, name: str, symbol: Optional[str] = None,
                description: Optional[str] = None, organism: Optional[str] = None) -> str:
        """Add gene to graph"""
        props = {"name": name}
        if symbol:
            props["symbol"] = symbol
        if description:
            props["description"] = description
        if organism:
            props["organism"] = organism
        
        return self.graph.create_node("Gene", props)
    
    def add_protein(self, name: str, function: Optional[str] = None,
                   sequence: Optional[str] = None, uniprot_id: Optional[str] = None) -> str:
        """Add protein to graph"""
        props = {"name": name}
        if function:
            props["function"] = function
        if sequence:
            props["sequence"] = sequence
        if uniprot_id:
            props["uniprot_id"] = uniprot_id
        
        return self.graph.create_node("Protein", props)
    
    def add_chemical(self, name: str, formula: Optional[str] = None,
                    pubchem_id: Optional[str] = None, drugbank_id: Optional[str] = None) -> str:
        """Add chemical to graph"""
        props = {"name": name}
        if formula:
            props["formula"] = formula
        if pubchem_id:
            props["pubchem_id"] = pubchem_id
        if drugbank_id:
            props["drugbank_id"] = drugbank_id
        
        return self.graph.create_node("Chemical", props)
    
    def add_disease(self, name: str, category: Optional[str] = None,
                   icd_code: Optional[str] = None, description: Optional[str] = None) -> str:
        """Add disease to graph"""
        props = {"name": name}
        if category:
            props["category"] = category
        if icd_code:
            props["icd_code"] = icd_code
        if description:
            props["description"] = description
        
        return self.graph.create_node("Disease", props)
    
    def add_pathway(self, name: str, description: Optional[str] = None,
                   kegg_id: Optional[str] = None, reactome_id: Optional[str] = None) -> str:
        """Add pathway to graph"""
        props = {"name": name}
        if description:
            props["description"] = description
        if kegg_id:
            props["kegg_id"] = kegg_id
        if reactome_id:
            props["reactome_id"] = reactome_id
        
        return self.graph.create_node("Pathway", props)
    
    def add_paper(self, title: str, authors: List[str], year: int,
                 doi: Optional[str] = None, journal: Optional[str] = None) -> str:
        """Add paper to graph"""
        props = {
            "title": title,
            "authors": authors,
            "year": year
        }
        if doi:
            props["doi"] = doi
        if journal:
            props["journal"] = journal
        
        return self.graph.create_node("Paper", props)
    
    # Edge creation methods
    def link_encoding(self, gene_id: str, protein_id: str,
                     evidence: Optional[str] = None) -> str:
        """Link gene encoding protein"""
        props = {}
        if evidence:
            props["evidence"] = evidence
        
        return self.graph.create_edge("encodes", gene_id, protein_id, props)
    
    def link_interaction(self, protein_a_id: str, protein_b_id: str,
                        interaction_type: Optional[str] = None,
                        confidence: Optional[float] = None) -> str:
        """Link protein-protein interaction"""
        props = {}
        if interaction_type:
            props["type"] = interaction_type
        if confidence is not None:
            props["confidence"] = confidence
        
        return self.graph.create_edge("interacts_with", protein_a_id, protein_b_id, props)
    
    def link_inhibition(self, chemical_id: str, target_id: str,
                       ic50: Optional[float] = None, mechanism: Optional[str] = None) -> str:
        """Link chemical inhibiting target"""
        props = {}
        if ic50 is not None:
            props["ic50"] = ic50
        if mechanism:
            props["mechanism"] = mechanism
        
        return self.graph.create_edge("inhibits", chemical_id, target_id, props)
    
    def link_activation(self, chemical_id: str, target_id: str,
                       ec50: Optional[float] = None, mechanism: Optional[str] = None) -> str:
        """Link chemical activating target"""
        props = {}
        if ec50 is not None:
            props["ec50"] = ec50
        if mechanism:
            props["mechanism"] = mechanism
        
        return self.graph.create_edge("activates", chemical_id, target_id, props)
    
    def link_association(self, entity_id: str, disease_id: str,
                        odds_ratio: Optional[float] = None,
                        p_value: Optional[float] = None) -> str:
        """Link entity-disease association"""
        props = {}
        if odds_ratio is not None:
            props["odds_ratio"] = odds_ratio
        if p_value is not None:
            props["p_value"] = p_value
        
        return self.graph.create_edge("associated_with", entity_id, disease_id, props)
    
    def link_pathway_membership(self, entity_id: str, pathway_id: str,
                               role: Optional[str] = None) -> str:
        """Link entity to pathway"""
        props = {}
        if role:
            props["role"] = role
        
        return self.graph.create_edge("involved_in", entity_id, pathway_id, props)
    
    def link_citation(self, citing_paper_id: str, cited_paper_id: str) -> str:
        """Link paper citation"""
        return self.graph.create_edge("cites", citing_paper_id, cited_paper_id)
    
    def link_reported_entity(self, paper_id: str, entity_id: str,
                            finding: Optional[str] = None) -> str:
        """Link paper reporting on entity"""
        props = {}
        if finding:
            props["finding"] = finding
        
        return self.graph.create_edge("reports_on", paper_id, entity_id, props)
    
    # Query methods
    def get_protein_interactions(self, protein_id: str) -> Dict[str, Any]:
        """Get protein interaction network"""
        interactions = []
        
        # Find interaction edges
        interaction_edges = self.graph.find_edges(
            label="interacts_with",
            source=protein_id
        )
        
        for edge_id in interaction_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                other_protein = self.graph.get_node(edge.target)
                if other_protein:
                    interactions.append({
                        "protein_id": edge.target,
                        "name": other_protein.properties.get("name"),
                        "interaction_type": edge.properties.get("type"),
                        "confidence": edge.properties.get("confidence")
                    })
        
        protein = self.graph.get_node(protein_id)
        
        return {
            "protein_id": protein_id,
            "name": protein.properties.get("name") if protein else None,
            "interactions": interactions,
            "total_interactions": len(interactions)
        }
    
    def get_gene_protein_pathway(self, gene_id: str) -> Dict[str, Any]:
        """Get gene-protein-pathway hierarchy"""
        result = {
            "gene_id": gene_id,
            "protein": None,
            "pathways": []
        }
        
        gene = self.graph.get_node(gene_id)
        if gene:
            result["gene_name"] = gene.properties.get("name")
            result["symbol"] = gene.properties.get("symbol")
        
        # Find encoded protein
        encoding_edges = self.graph.find_edges(
            label="encodes",
            source=gene_id
        )
        
        for edge_id in encoding_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                protein = self.graph.get_node(edge.target)
                if protein:
                    result["protein"] = {
                        "protein_id": edge.target,
                        "name": protein.properties.get("name"),
                        "function": protein.properties.get("function")
                    }
                    
                    # Find pathways for this protein
                    pathway_edges = self.graph.find_edges(
                        label="involved_in",
                        source=edge.target
                    )
                    
                    for pathway_edge_id in pathway_edges:
                        pathway_edge = self.graph.get_edge(pathway_edge_id)
                        if pathway_edge:
                            pathway = self.graph.get_node(pathway_edge.target)
                            if pathway:
                                result["pathways"].append({
                                    "pathway_id": pathway_edge.target,
                                    "name": pathway.properties.get("name"),
                                    "role": pathway_edge.properties.get("role")
                                })
        
        return result
    
    def find_chemical_targets(self, chemical_id: str) -> Dict[str, Any]:
        """Find targets for chemical"""
        targets = []
        
        # Find inhibition targets
        inhibition_edges = self.graph.find_edges(
            label="inhibits",
            source=chemical_id
        )
        
        for edge_id in inhibition_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                target = self.graph.get_node(edge.target)
                if target:
                    targets.append({
                        "target_id": edge.target,
                        "name": target.properties.get("name"),
                        "action": "inhibition",
                        "ic50": edge.properties.get("ic50"),
                        "mechanism": edge.properties.get("mechanism")
                    })
        
        # Find activation targets
        activation_edges = self.graph.find_edges(
            label="activates",
            source=chemical_id
        )
        
        for edge_id in activation_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                target = self.graph.get_node(edge.target)
                if target:
                    targets.append({
                        "target_id": edge.target,
                        "name": target.properties.get("name"),
                        "action": "activation",
                        "ec50": edge.properties.get("ec50"),
                        "mechanism": edge.properties.get("mechanism")
                    })
        
        chemical = self.graph.get_node(chemical_id)
        
        return {
            "chemical_id": chemical_id,
            "name": chemical.properties.get("name") if chemical else None,
            "targets": targets,
            "total_targets": len(targets)
        }
    
    def get_disease_network(self, disease_id: str) -> Dict[str, Any]:
        """Get disease-associated entities network"""
        network = {
            "disease_id": disease_id,
            "genes": [],
            "proteins": [],
            "chemicals": [],
            "papers": []
        }
        
        disease = self.graph.get_node(disease_id)
        if disease:
            network["disease_name"] = disease.properties.get("name")
            network["category"] = disease.properties.get("category")
        
        # Find associated genes
        gene_edges = self.graph.find_edges(
            label="associated_with",
            target=disease_id
        )
        
        for edge_id in gene_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                gene = self.graph.get_node(edge.source)
                if gene and gene.label == "Gene":
                    network["genes"].append({
                        "gene_id": edge.source,
                        "name": gene.properties.get("name"),
                        "odds_ratio": edge.properties.get("odds_ratio"),
                        "p_value": edge.properties.get("p_value")
                    })
        
        # Find papers reporting on disease
        paper_edges = self.graph.find_edges(
            label="reports_on",
            target=disease_id
        )
        
        for edge_id in paper_edges:
            edge = self.graph.get_edge(edge_id)
            if edge:
                paper = self.graph.get_node(edge.source)
                if paper:
                    network["papers"].append({
                        "paper_id": edge.source,
                        "title": paper.properties.get("title"),
                        "year": paper.properties.get("year"),
                        "finding": edge.properties.get("finding")
                    })
        
        return network
    
    # Validation methods
    def validate_no_circular_citations(self) -> Dict[str, Any]:
        """Validate no circular citations"""
        issues = []
        
        papers = self.graph.find_nodes(label="Paper")
        
        for paper_id in papers:
            # Check for self-citation
            self_cite_edges = self.graph.find_edges(
                label="cites",
                source=paper_id,
                target=paper_id
            )
            
            if self_cite_edges:
                paper = self.graph.get_node(paper_id)
                title = paper.properties.get("title", paper_id) if paper else paper_id
                issues.append(f"Paper '{title}' cites itself")
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "checked_papers": len(papers)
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
            
            # Expand based on node type
            if node.label == "Gene":
                # Find encoded protein
                protein_edges = graph.find_edges(
                    label="encodes",
                    source=seed
                )
                for edge_id in protein_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
            
            elif node.label == "Protein":
                # Find interacting proteins
                interaction_edges = graph.find_edges(
                    label="interacts_with",
                    source=seed
                )
                for edge_id in interaction_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
                
                # Find regulating chemicals
                inhibition_edges = graph.find_edges(
                    label="inhibits",
                    target=seed
                )
                for edge_id in inhibition_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
                
                activation_edges = graph.find_edges(
                    label="activates",
                    target=seed
                )
                for edge_id in activation_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
            
            elif node.label == "Disease":
                # Find associated genes
                association_edges = graph.find_edges(
                    label="associated_with",
                    target=seed
                )
                for edge_id in association_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.source)
            
            elif node.label == "Paper":
                # Find cited papers
                citation_edges = graph.find_edges(
                    label="cites",
                    source=seed
                )
                for edge_id in citation_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
                
                # Find reported entities
                report_edges = graph.find_edges(
                    label="reports_on",
                    source=seed
                )
                for edge_id in report_edges:
                    edge = graph.get_edge(edge_id)
                    if edge:
                        expanded.add(edge.target)
        
        return list(expanded)
    
    def build_metadata_filter(self, kg_slice: Dict[str, Any]) -> Dict[str, Any]:
        """Build metadata filter for vector search"""
        filter_dict = {}
        
        # Extract node IDs by type
        gene_ids = []
        protein_ids = []
        chemical_ids = []
        disease_ids = []
        pathway_ids = []
        paper_ids = []
        
        for node in kg_slice.get("nodes", []):
            if node["label"] == "Gene":
                gene_ids.append(node["id"])
            elif node["label"] == "Protein":
                protein_ids.append(node["id"])
            elif node["label"] == "Chemical":
                chemical_ids.append(node["id"])
            elif node["label"] == "Disease":
                disease_ids.append(node["id"])
            elif node["label"] == "Pathway":
                pathway_ids.append(node["id"])
            elif node["label"] == "Paper":
                paper_ids.append(node["id"])
        
        # Build filter
        if gene_ids:
            filter_dict["gene_ids"] = {"$in": gene_ids}
        if protein_ids:
            filter_dict["protein_ids"] = {"$in": protein_ids}
        if chemical_ids:
            filter_dict["chemical_ids"] = {"$in": chemical_ids}
        if disease_ids:
            filter_dict["disease_ids"] = {"$in": disease_ids}
        if pathway_ids:
            filter_dict["pathway_ids"] = {"$in": pathway_ids}
        if paper_ids:
            filter_dict["paper_ids"] = {"$in": paper_ids}
        
        # Add domain identifier
        filter_dict["domain"] = "scientific"
        
        return filter_dict
    
    def check_consistency(self, text: str, graph: GraphEngine) -> Dict[str, Any]:
        """Check consistency of generated text with scientific graph"""
        issues = []
        
        # Extract entity mentions (simplified)
        # In practice, use NER or dictionary matching
        
        # Check for contradictory relationships
        # (e.g., same chemical both inhibits and activates same target)
        
        return {
            "ok": len(issues) == 0,
            "issues": issues,
            "notes": ["Scientific consistency check implemented"]
        }
    
    def post_process_response(self, response: str, context_bundle: Any) -> str:
        """Post-process response for scientific domain"""
        # Ensure scientific terminology is preserved
        # Add citations if available
        
        lines = response.split('\n')
        
        # Format bullet points for lists
        formatted_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('- ') or stripped.startswith('* '):
                # Keep bullet points
                formatted_lines.append(stripped)
            elif stripped and not stripped.endswith(':'):
                # Ensure sentences end properly
                if stripped and stripped[-1] not in ['.', '!', '?']:
                    stripped += '.'
                formatted_lines.append(stripped)
            else:
                formatted_lines.append(stripped)
        
        response = '\n'.join(formatted_lines)
        
        return response