import os
import pickle
import pandas as pd
 
# Main Folder
load_dir = "path/to/the/data/"
# All saved files
files=os.listdir(load_dir_graphs)
# Load the graphset: contanines the images, the spatial graph and some associated features
graph_set={}
j=0
for i in range(len(files)):
    with open(load_dir_graphs+files[i], 'rb') as handle:
        b = pickle.load(handle)
    graph_set[j]=b
    j+=1
 
# Dataset Exploration
patients=[]
slices=[]
distance=[]
density=[]
area=[]
x=[]
y=[]
adj=[]
for i in range(len(graph_set)):
    # Patient code
    patients+=[graph_set[i]['patient']]
    # Slice code
    slices+=[graph_set[i]['slice']]
    # Distance from the boundary of the slice [0,1] where 0 is the internal boundary and 1 the external
    distance+=[graph_set[i]['distance']]
    # Density of clusters in the sorrounding area
    density+=[graph_set[i]['density']]
    # Coordinates in 2d of the graph within the slice
    x+=[graph_set[i]['centroid-0']]
    y+=[graph_set[i]['centroid-1']]
    # Adjacency matrix: the adjacency matrix has the following shape (n_nodes,n_nodes,2)
    # On the diagonal there are the nodes coordinates
    # On the off-diagonal there are either (0,0) if there is no edge connecting the nodes i,j
    # or (length,width) if there is an edge connecting the nodes. 
    # The length and width represent the length and width of the portion under the edge
    # of the underling image
    adj+=[graph_set[i]['adj']]
    # Area of the fibrotic tissue considered
    try:
        area+=[graph_set[i]['area']]
    except:
        area+=[]
 
# The edge attribute considered in our work can be computed as a proxy of the percentage of area under the edge:
# adj+=(graph_set[i]['adj'][:,:,0]*graph_set[i]['adj'][:,:,1])/graph_set[i]['area']

df = pd.DataFrame({
    'patient': patients,
    'slice': slices,
    'distance': distance,
    'density': density,
    'x': x,
    'y': y,
    'area': area,
    'adj': adj
})