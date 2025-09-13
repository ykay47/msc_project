import networkx as nx
import numpy as np
import pandas as pd

def extract_graph_features(adj_matrix, area, distance, density, centroid_x, centroid_y):
    # extract graph features from adjacency matrix
    if len(adj_matrix.shape) == 4:
        adj_matrix = adj_matrix.squeeze(0)
    
    num_nodes = adj_matrix.shape[0]
    
    distances = adj_matrix[:, :, 0]  # edge lengths
    widths = adj_matrix[:, :, 1]     # edge widths
    
    np.fill_diagonal(distances, 0)
    np.fill_diagonal(widths, 0)
    
    # build graphs for distance and area (length * width)
    G_distance = nx.Graph()
    G_distance.add_nodes_from(range(num_nodes))
    
    G_area = nx.Graph()
    G_area.add_nodes_from(range(num_nodes))
    
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if distances[i, j] > 0 and widths[i, j] > 0:
                G_distance.add_edge(i, j, weight=distances[i, j])
                G_area.add_edge(i, j, weight=distances[i, j] * widths[i, j])  # proxy area = length * width
    
    # basic features
    features = {
        'area': area,
        'density': density,
        'centroid_x': centroid_x,
        'centroid_y': centroid_y,
        'tissue_distance': distance
    }
    
    # holes from euler characteristic
    features['num_holes'] = max(0, G_distance.number_of_edges() - G_distance.number_of_nodes() + nx.number_connected_components(G_distance))
    
    # edge weight stats using proxy area (length * width)
    edge_areas = [G_area[u][v]['weight'] for u, v in G_area.edges()]
    features['min_edge_weight'] = min(edge_areas) if edge_areas else 0.0
    features['max_edge_weight'] = max(edge_areas) if edge_areas else 0.0
    features['avg_edge_weight'] = np.mean(edge_areas) if edge_areas else 0.0
    
    # shortest paths on largest component using distances
    G_connected = G_distance if nx.is_connected(G_distance) else G_distance.subgraph(max(nx.connected_components(G_distance), key=len)).copy()
    
    all_pairs_distances = dict(nx.all_pairs_dijkstra_path_length(G_connected))
    
    shortest_paths = []
    for source in all_pairs_distances:
        for target, path_length in all_pairs_distances[source].items():
            if source != target:
                shortest_paths.append(path_length)
    
    features['min_shortest_path_weighted'] = min(shortest_paths) if shortest_paths else 0.0
    features['max_shortest_path_weighted'] = max(shortest_paths) if shortest_paths else 0.0
    features['avg_shortest_path_weighted'] = np.mean(shortest_paths) if shortest_paths else 0.0
    
    return features

def add_graph_features_to_df(df, target_patient):
    # add extracted features to dataframe for patient
    patient_data = df[df['patient'] == target_patient].copy()
    features_list = []
    for _, row in patient_data.iterrows():
        features = extract_graph_features(row['adj'], row['area'], row['distance'], row['density'], row['x'], row['y'])
        features['slice'] = row['slice']
        features['patient'] = row['patient']
        features['label'] = row['label'] 
        features_list.append(features)
    return pd.DataFrame(features_list)