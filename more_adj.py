import os
import pickle
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

class GraphAnalyser:
    def __init__(self, load_dir_graphs):
        self.load_dir_graphs = load_dir_graphs
        self.graph_set = self._load_all_graphs()
        
    def _load_all_graphs(self):
        # load all pickle files
        files = [f for f in os.listdir(self.load_dir_graphs) if f.endswith('.pickle')]
        graph_set = {}
        for j, file in enumerate(files):
            try:
                with open(os.path.join(self.load_dir_graphs, file), 'rb') as handle:
                    graph_set[j] = pickle.load(handle)
            except: 
                continue
        print(f"Loaded {len(graph_set)} graphs")
        return graph_set
    
    def find_graph_by_label(self, target_label, patient_id=None):
        # find graphs matching label and optional patient
        return [{'index': idx, 'patient': gd.get('patient'), 'slice': gd.get('slice'), 
                'label': str(gd.get('label', '')).strip(), 'data': gd}
                for idx, gd in self.graph_set.items()
                if str(gd.get('label', '')).strip() == str(target_label).strip() and 
                (patient_id is None or gd.get('patient') == patient_id)]
    
    def create_networkx_graph(self, adj_matrix):
        # build graph and positions from adj matrix
        if len(adj_matrix.shape) == 4: 
            adj_matrix = adj_matrix.squeeze()
        if len(adj_matrix.shape) != 3: 
            return None, None, {}
        
        num_nodes = adj_matrix.shape[0]
        G = nx.Graph()
        pos = {i+1: (adj_matrix[i,i,1], adj_matrix[i,i,0]) for i in range(num_nodes)}
        G.add_nodes_from(range(1, num_nodes+1))
        
        edge_data = {}
        for i in range(num_nodes):
            for j in range(i+1, num_nodes):
                edge_length, edge_weight = adj_matrix[i,j,0], adj_matrix[i,j,1]
                if edge_length > 0 and edge_weight > 0:
                    G.add_edge(i+1, j+1, length=edge_length, weight=edge_weight)
                    edge_data[(i+1, j+1)] = {'length': edge_length, 'weight': edge_weight}
        
        return G, pos, edge_data
    
    def analyse_complete(self, target_label, patient_id='E10615_MYH7'):
        # full analysis for target label
        print(f"\nCOMPLETE ANALYSIS FOR LABEL {target_label}\n" + "="*70)
        
        found_graphs = self.find_graph_by_label(target_label, patient_id)
        if not found_graphs:
            print(f"No graphs found with label '{target_label}' for patient '{patient_id}'")
            return
        
        graph_data = found_graphs[0]['data']
        print(f"Found graph: Patient {found_graphs[0]['patient']}, Slice {found_graphs[0]['slice']}")
        
        # coordinate comparison
        print("\n1. COORDINATE COMPARISON:")
        if 'image' in graph_data and 'adj' in graph_data:
            image, adj_matrix = graph_data['image'], graph_data['adj']
            if len(adj_matrix.shape) == 4: 
                adj_matrix = adj_matrix.squeeze(0)
            
            num_nodes = adj_matrix.shape[0]
            coords_1 = np.array([[adj_matrix[i,i,1], adj_matrix[i,i,0]] for i in range(num_nodes)])
            coords_2 = np.array([[adj_matrix[i,i,0], adj_matrix[i,i,1]] for i in range(num_nodes)])
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
            cmap = ListedColormap(['white', 'black'])
            
            # plot both coordinate sets
            for ax, coords, colour, title_suffix in [(ax1, coords_1, 'red', 'X from Layer 1, Y from Layer 0'),
                                                     (ax2, coords_2, 'blue', 'X from Layer 0, Y from Layer 1')]:
                ax.imshow(image, cmap=cmap, interpolation='nearest', origin='lower')
                ax.scatter(coords[:,0], coords[:,1], c=colour, s=80, zorder=5, alpha=0.9)
                ax.set_title(f'{title_suffix}\nLabel: {target_label}', fontweight='bold')
                ax.axis('off')
            
            plt.tight_layout()
            plt.savefig(f'coordinate_comparison_label_{target_label}.png', dpi=300, bbox_inches='tight')
            plt.show()
            print(f"Coordinate ranges: X {coords_1[:,0].min():.1f} to {coords_1[:,0].max():.1f}, Y {coords_1[:,1].min():.1f} to {coords_1[:,1].max():.1f}")
        
        print("\n" + "-"*50)
        
        # spatial graph visualisation
        print("\n2. SPATIAL GRAPH VISUALISATION:")
        adj_matrix = graph_data.get('adj', None)
        if adj_matrix is not None:
            G, pos, edge_data = self.create_networkx_graph(adj_matrix)
            if G and G.number_of_nodes() > 0:
                fig, ax = plt.subplots(1, 1, figsize=(12, 10))
                ax.set_title(f"Spatial Graph - Label: {target_label}\n{G.number_of_nodes()} Nodes, {G.number_of_edges()} Edges", 
                            fontsize=14, fontweight='bold', pad=20)
                
                if G.number_of_edges() > 0:
                    all_weights = [edge_data[e]['weight'] if e in edge_data else edge_data[(e[1],e[0])]['weight'] for e in G.edges()]
                    min_weight, max_weight = min(all_weights), max(all_weights)
                    weight_range = max_weight - min_weight if max_weight > min_weight else 1
                    
                    # draw edges with width based on weight
                    for edge in G.edges():
                        edge_info = edge_data.get(edge, edge_data.get((edge[1], edge[0])))
                        if edge_info:
                            length, weight = edge_info['length'], edge_info['weight']
                            line_width = 1 + (weight - min_weight) / weight_range * 7 if weight_range > 0 else 4
                            x_coords = [pos[edge[0]][0], pos[edge[1]][0]]
                            y_coords = [pos[edge[0]][1], pos[edge[1]][1]]
                            ax.plot(x_coords, y_coords, color='darkblue', linewidth=line_width, alpha=0.8, zorder=1)
                            
                            if G.number_of_edges() <= 20:
                                mid_x, mid_y = (sum(x_coords)/2, sum(y_coords)/2)
                                ax.text(mid_x, mid_y, f"L:{length:.3f}\nW:{weight:.3f}", fontsize=7, ha='center', va='center',
                                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='grey', alpha=0.8), zorder=3)
                
                # draw nodes
                node_coords = np.array([[pos[node][0], pos[node][1]] for node in G.nodes()])
                node_sizes = [G.degree(node) * 200 + 300 for node in G.nodes()]
                ax.scatter(node_coords[:,0], node_coords[:,1], s=node_sizes, c='lightblue', 
                          edgecolors='darkblue', linewidths=2, alpha=0.9, zorder=4)
                
                # label nodes
                for node in G.nodes():
                    ax.text(pos[node][0], pos[node][1], str(node), fontsize=10, fontweight='bold', 
                           ha='center', va='center', color='darkblue', zorder=5)
                
                ax.set_aspect('equal', adjustable='box')
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig(f'spatial_graph_label_{target_label}.png', dpi=300, bbox_inches='tight')
                plt.show()
                print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        
        print("\n" + "-"*50)
        
        # adjacency matrix display
        print("\n3. ADJACENCY MATRIX DISPLAY:")
        if adj_matrix is not None:
            if len(adj_matrix.shape) == 4: 
                adj_matrix = adj_matrix.squeeze()
            G, pos, edge_data = self.create_networkx_graph(adj_matrix)
            
            fig, ax = plt.subplots(1, 1, figsize=(10, 12))
            ax.axis('off')
            
            main_title = (f"Adjacency Matrix - Label: {target_label}\n"
                         f"Patient: {found_graphs[0]['patient']}, Slice: {found_graphs[0]['slice']}\n"
                         f"Shape: ({adj_matrix.shape[2]}, {adj_matrix.shape[0]}, {adj_matrix.shape[0]})")
            fig.suptitle(main_title, fontsize=12, fontweight='bold')
            
            # build text for matrix
            matrix_text = ("Layer 0 (Y-coordinates and edge lengths):\n" + "="*70 + "\n" +
                          np.array2string(adj_matrix[:,:,0], precision=3, suppress_small=True, max_line_width=120, separator='  ') +
                          "\n\nLayer 1 (X-coordinates and edge weights):\n" + "="*70 + "\n" +
                          np.array2string(adj_matrix[:,:,1], precision=3, suppress_small=True, max_line_width=120, separator='  ') +
                          "\n\nNODE COORDINATES:\n" + "="*70 + "\n")
            
            for i in range(adj_matrix.shape[0]):
                matrix_text += f"Node {i+1:2d}: X={adj_matrix[i,i,1]:8.3f}, Y={adj_matrix[i,i,0]:8.3f}\n"
            
            if G:
                matrix_text += f"\nGraph statistics: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n"
            
            ax.text(0.05, 0.95, matrix_text, transform=ax.transAxes, fontsize=8, 
                   verticalalignment='top', horizontalalignment='left', fontfamily='monospace', fontweight='bold')
            
            plt.savefig(f'adjacency_matrix_label_{target_label}.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        print(f"\nComplete analysis finished for label {target_label}")
        print("All visualisations saved as PNG files.")

def analyse_graph(label, load_dir = "path/to/the/data/", patient='E10615_MYH7'):
    # run analyser for graph
    analyser = GraphAnalyser(load_dir)
    analyser.analyse_complete(label, patient)

if __name__ == "__main__":
    analyse_graph(6028)