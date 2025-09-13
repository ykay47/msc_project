import networkx as nx
import numpy as np
from data_loader import load_graphs

def detect_edge_crossings(G: nx.Graph, pos: dict) -> list:
    # detect edge crossings using orientation test
    
    def orientation(A: tuple, B: tuple, C: tuple) -> float:
        return (C[1] - A[1]) * (B[0] - A[0]) - (B[1] - A[1]) * (C[0] - A[0])
    
    def edges_intersect(p1: tuple, p2: tuple, p3: tuple, p4: tuple) -> bool:
        cond1 = orientation(p1, p3, p4) * orientation(p2, p3, p4) < 0
        cond2 = orientation(p1, p2, p3) * orientation(p1, p2, p4) < 0
        return cond1 and cond2
    
    edges = list(G.edges())
    crossings = []
    
    # check pairs of edges
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            edge1, edge2 = edges[i], edges[j]
            
            # skip adjacent edges
            if len(set(edge1).intersection(set(edge2))) > 0:
                continue
            
            p1, p2 = pos[edge1[0]], pos[edge1[1]]
            p3, p4 = pos[edge2[0]], pos[edge2[1]]
            
            if edges_intersect(p1, p2, p3, p4):
                crossings.append({'edge1': edge1, 'edge2': edge2})
    
    return crossings

def create_graph_and_check_crossings(adj_matrix):
    # create networkx graph and check crossings
    if len(adj_matrix.shape) == 4:
        adj_matrix = adj_matrix.squeeze()
    if len(adj_matrix.shape) != 3:
        return None, None, []
    
    num_nodes = adj_matrix.shape[0]
    G = nx.Graph()
    pos = {i: (adj_matrix[i, i, 0], adj_matrix[i, i, 1]) for i in range(num_nodes)}
    G.add_nodes_from(range(num_nodes))
    
    # add edges based on weights
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            binary_weight, actual_weight = adj_matrix[i, j, 0], adj_matrix[i, j, 1]
            if binary_weight > 0 and actual_weight > 0:
                G.add_edge(i, j, weight=actual_weight)
    
    return G, pos, detect_edge_crossings(G, pos)

def process_patient_graphs(load_dir: str, patient_id: str) -> list:
    # load graphs for patient and return labels with crossings
    graph_set = load_graphs(load_dir)
    
    patient_graphs = [(i, graph) for i, graph in graph_set.items() if graph['patient'] == patient_id]
    
    if not patient_graphs:
        print(f"No graphs found for patient {patient_id}.")
        return []
    
    graphs_with_crossings = []
    
    # process each patient graph
    for graph_idx, graph_data in patient_graphs:
        try:
            # extract adj array
            adj = graph_data['adj']
            adj_array = np.array(adj)
            
            # check shape
            if adj_array.ndim != 3 or adj_array.shape[2] != 2:
                print(f"Skipping graph {graph_idx}: expected shape (num_nodes, num_nodes, 2), got {adj_array.shape}")
                continue
            
            num_nodes = adj_array.shape[0]
            
            # build graph
            G = nx.Graph()
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    if adj_array[i, j, 0] > 0 and adj_array[i, j, 1] > 0:
                        G.add_edge(i, j)
            
            # extract positions
            pos = {i: (adj_array[i, i, 1], adj_array[i, i, 0]) for i in range(num_nodes)}
            
            # skip if no edges
            if not G.edges():
                print(f"Skipping graph {graph_idx}: no valid edges found.")
                continue
            
            # detect crossings
            crossings = detect_edge_crossings(G, pos)
            
            # add label if crossings found
            if crossings:
                graph_label = graph_data.get('label', f"graph_{graph_idx}")
                graphs_with_crossings.append(str(graph_label).strip())
        
        except KeyError as e:
            print(f"Skipping graph {graph_idx}: missing key {e}")
        except Exception as e:
            print(f"Error processing graph {graph_idx}: {e}")
    
    return graphs_with_crossings

if __name__ == "__main__":
    LOAD_DIR = "path/to/the/data/"
    PATIENT_ID = "E10615_MYH7"
    
    crossing_graphs = process_patient_graphs(LOAD_DIR, PATIENT_ID)
    
    if crossing_graphs:
        print(f"Graphs with edge crossings for patient {PATIENT_ID}: {crossing_graphs}")
    else:
        print(f"No graphs with edge crossings found for patient {PATIENT_ID}.")