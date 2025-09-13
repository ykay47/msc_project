import networkx as nx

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

def create_graph_from_adj(adj_matrix):
    # create graph from adj matrix
    if len(adj_matrix.shape) == 4:
        adj_matrix = adj_matrix.squeeze(0)
    num_nodes = adj_matrix.shape[0]
    G = nx.Graph()
    pos = {i: (adj_matrix[i, i, 0], adj_matrix[i, i, 1]) for i in range(num_nodes)}
    G.add_nodes_from(range(num_nodes))
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if adj_matrix[i, j, 0] > 0 and adj_matrix[i, j, 1] > 0:
                G.add_edge(i, j, weight=adj_matrix[i, j, 1])
    return G, pos

def create_graph_and_check_crossings(adj_matrix):
    # create graph and detect crossings
    G, pos = create_graph_from_adj(adj_matrix)
    crossings = detect_edge_crossings(G, pos) if G.edges() else []
    return G, pos, crossings