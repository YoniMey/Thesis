import networkx as nx
import plotly.graph_objects as go
import numpy as np
from collections import defaultdict
import os
from tre.utils.data_utils import load_dataset
from tre.domain.entities import TLink

# --- Configuration ---
DATA_PATH = r"C:\Studies\MS\research\NEED_TO_FIND_A_NAME\Experiments\Final\data\TimebankNT\timebankNT_start_point_docs_cleaned.pkl"
OUTPUT_FILE = "unknown_topology_matrix.html"
TLINK_LIMIT = 1500
EXCLUDED_DOC = "ed980111.1130.0089"
UNKNOWN_LABELS = {"UNKNOWN", "VAGUE", "UNKNOWN_START_POINT"}

def main():
    print("Loading dataset...")
    timebankNT_start_points_docs = load_dataset(path=DATA_PATH)
    
    # Filter documents
    filtered_docs = timebankNT_start_points_docs
    # filtered_docs = {
    #     name: doc for name, doc in timebankNT_start_points_docs.items() 
    #     if len(doc.tlinks) <= TLINK_LIMIT and doc.name != EXCLUDED_DOC
    # }
    print(f"Number of documents to process: {len(filtered_docs)}")

    html_reports = []

    for doc_name, doc in filtered_docs.items():
        print(f"\nProcessing document: {doc_name}")
        
        # 1. Cluster Identification (The Skeleton)
        G = nx.Graph()
        
        # Collect all entities and edges
        # We need to access tlinks via doc.tlink_closure.all_tlinks as per instructions/verification
        if not hasattr(doc, 'tlink_closure') or not hasattr(doc.tlink_closure, 'all_tlinks'):
             print(f"Skipping {doc_name}: No tlink_closure.all_tlinks found.")
             continue
             
        all_tlinks = doc.tlink_closure.all_tlinks.values()
        
        # Add nodes (entities) and determinate edges
        all_entities = set()
        
        for tlink in all_tlinks:
            source = tlink.source
            target = tlink.target
            all_entities.add(source)
            all_entities.add(target)
            
            relation_label = tlink.relation.name if hasattr(tlink.relation, 'name') else str(tlink.relation)
            
            if relation_label not in UNKNOWN_LABELS:
                G.add_edge(source, target)
        
        # Add isolated nodes to the graph as well so they get a cluster ID
        for entity in all_entities:
            if entity not in G:
                G.add_node(entity)

        # Identify Connected Components (Clusters)
        # Using sorted to ensure determinism if possible, though sets are unordered
        connected_components = sorted(list(nx.connected_components(G)), key=len, reverse=True)
        
        entity_to_cluster = {}
        for cluster_id, component in enumerate(connected_components):
            for entity in component:
                entity_to_cluster[entity] = cluster_id
        
        # 2. Matrix Preparation
        # Sort entities: Primary key = Cluster ID, Secondary = Entity ID (for stable sort within cluster)
        # Assuming entities have IDs or some comparable attribute suitable for secondary sort
        sorted_entities = sorted(list(all_entities), key=lambda e: (entity_to_cluster.get(e, -1), e.id if hasattr(e, 'id') else str(e)))
        
        n_entities = len(sorted_entities)
        if n_entities == 0:
             print(f"Skipping {doc_name}: No entities found.")
             continue

        # Map entity to matrix index
        entity_to_index = {entity: i for i, entity in enumerate(sorted_entities)}
        
        # Initialize matrix with specific values
        # 0: None (Diagonal/Empty) using slightly different logic for heatmap usually 0 is fine
        # We need logic for: 0=None, 1=Unknown(Red), 2=Known(Green)
        matrix = np.zeros((n_entities, n_entities))
        
        # Text for hover
        hover_text = [["" for _ in range(n_entities)] for _ in range(n_entities)]
        
        # Track stats
        unknown_intra_cluster = 0
        unknown_inter_cluster = 0
        total_unknowns = 0

        # Fill Matrix
        for tlink in all_tlinks:
            source = tlink.source
            target = tlink.target
            
            if source not in entity_to_index or target not in entity_to_index:
                continue
                
            i, j = entity_to_index[source], entity_to_index[target]
            
            relation_label = tlink.relation.name if hasattr(tlink.relation, 'name') else str(tlink.relation)
            is_unknown = relation_label in UNKNOWN_LABELS
            
            # Value assignment
            value = 1 if is_unknown else 2
            
            # Fill symmetric for undirected visualization or just directed? 
            # Usually adjacency matrices for undirected graphs are symmetric.
            # However, TLinks are often directed. For heatmap, we usually show full N*N.
            # Logic: If A->B is relation X, cell [A,B] gets X.
            
            matrix[i][j] = value
            # Note: If we want a symmetric look for "connectedness", we might mirror, 
            # but relations like "BEFORE" are directional. "UNKNOWN" is usually symmetric logic-wise.
            # Let's fill just the [i][j] cell to be precise to the TLinks.
            
            # Hover Info
            s_cluster = entity_to_cluster.get(source, -1)
            t_cluster = entity_to_cluster.get(target, -1)
            
            info = (f"Source: {source.text} ({s_cluster})<br>"
                    f"Target: {target.text} ({t_cluster})<br>"
                    f"Relation: {relation_label}<br>"
                    f"Cluster {s_cluster} -> Cluster {t_cluster}")
            hover_text[i][j] = info

            # Stats (Count each relation once)
            if is_unknown:
                total_unknowns += 1
                if s_cluster == t_cluster:
                    unknown_intra_cluster += 1
                else:
                    unknown_inter_cluster += 1
        
        # 3. Statistical Analysis
        if total_unknowns > 0:
            pct_intra = (unknown_intra_cluster / total_unknowns) * 100
            pct_inter = (unknown_inter_cluster / total_unknowns) * 100
            print(f"  Total UNKNOWNS: {total_unknowns}")
            print(f"  Intra-Cluster: {unknown_intra_cluster} ({pct_intra:.1f}%)")
            print(f"  Inter-Cluster: {unknown_inter_cluster} ({pct_inter:.1f}%)")
        else:
            print("  No UNKNOWN relations found.")

        # 4. Visualization (Plotly Heatmap)
        # Custom colorscale: 0=White, 1=Red, 2=Green
        colorscale = [
            [0.0, 'white'],
            [0.33, 'white'], 
            [0.33, 'red'],
            [0.66, 'red'],
            [0.66, 'green'],
            [1.0, 'green']
        ]

        # Entity IDs for axes
        axis_labels = [f"{e.id} (C{entity_to_cluster.get(e)})" for e in sorted_entities]
        
        heatmap = go.Heatmap(
            z=matrix,
            x=axis_labels,
            y=axis_labels,
            colorscale=colorscale,
            zmin=0,
            zmax=2,
            hoverinfo='text',
            text=hover_text,
            showscale=False # Optional: hide legend if it's just 3 distinct colors
        )
        
        layout = go.Layout(
            title=f"Topology Analysis: {doc_name}<br>Unknowns: {total_unknowns} (Intra: {unknown_intra_cluster} | Inter: {unknown_inter_cluster})",
            xaxis=dict(title="Target Entity", tickangle=-90),
            yaxis=dict(title="Source Entity", autorange="reversed"), # Top-down
            width=800,
            height=800
        )
        
        fig = go.Figure(data=[heatmap], layout=layout)
        
        # Instead of writing distinct files, I'll append divs to one big HTML or just save the last one?
        # User asked for "unknown_topology_matrix.html".
        # If multiple docs, a single HTML with multiple figures is best.
        html_reports.append(fig.to_html(full_html=False, include_plotlyjs='cdn'))
    
    # Write combined HTML
    print(f"\nGeneratring output file: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write("<html><head><title>Topology Analysis</title></head><body>")
        for report in html_reports:
            f.write(report)
            f.write("<hr>")
        f.write("</body></html>")
    
    print("Done.")

if __name__ == "__main__":
    main()
