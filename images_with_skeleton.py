import os
import pickle
import numpy as np
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt

# function to save combined image mask and spatial graph
def save_combined_mask_and_graph(graph_data, save_path, title="Combined Image Mask and Spatial Graph"):
    """
    Save the image mask with the spatial graph overlaid on top
    """
    image = graph_data['image']
    adj_matrix = graph_data['adj']
    
    # handle extra dimension if present in adjacency matrix
    if len(adj_matrix.shape) == 4:
        adj_matrix = adj_matrix.squeeze(0)

    num_nodes = adj_matrix.shape[0]

    # get node coordinates from diagonal entries - SWAP X and Y
    node_coords = []
    for i in range(num_nodes):
        x_coord = adj_matrix[i, i, 1]  # Use second value as X
        y_coord = adj_matrix[i, i, 0]  # Use first value as Y
        node_coords.append([x_coord, y_coord])
    node_coords = np.array(node_coords)

    plt.figure(figsize=(10, 8))
    
    # display the image mask with white background and black fibrotic regions
    colors = ['white', 'black']  # background white, tissue region black
    cmap = ListedColormap(colors)
    plt.imshow(image, cmap=cmap, interpolation='nearest', origin='lower')
    
    # plot edges
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                edge_length = adj_matrix[i, j, 0]
                edge_width = adj_matrix[i, j, 1]
                if edge_length > 0 and edge_width > 0:
                    plt.plot(
                        [node_coords[i, 0], node_coords[j, 0]],
                        [node_coords[i, 1], node_coords[j, 1]],
                        alpha=0.8, linewidth=5,
                        c="#d52121" # MANUALLY CHANGE EDGE COLOUR HERE
                    )

    # plot nodes
    plt.scatter(
        node_coords[:, 0], node_coords[:, 1],
        s=180, zorder=5, alpha=1.0,
        c="#d52121" # MANUALLY CHANGE NODE COLOUR HERE
    )

    # remove node labels, x/y axis, and grid
    # plt.title(title, fontweight='bold', fontsize=14)  # Commented out to remove title
    plt.axis('off')  # removes x/y axis and labels
    
    # print coordinate info for debugging
    # print(f"Image shape: {image.shape}")
    # print(f"Node coordinates range: X({node_coords[:, 0].min():.1f} to {node_coords[:, 0].max():.1f}), Y({node_coords[:, 1].min():.1f} to {node_coords[:, 1].max():.1f})")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# function to save a single graph based on user label
def save_graph_by_label(graph_set_all, target_patient, target_label, save_dir):
    """
    Save the combined image mask and spatial graph for a specific label of a patient.
    """
    graph_list_patient = []
    available_labels = []
    for i, data in graph_set_all.items():
        graph_data = data['graph_data']
        label = str(graph_data.get('label', f'unknown_{i}')).strip()  # convert to string and strip whitespace
        available_labels.append(label)
        if graph_data['patient'] == target_patient and label == str(target_label).strip():
            graph_list_patient.append({
                'graph_data': graph_data,
                'original_filename': data['filename']
            })

    if not graph_list_patient:
        print(f"No graphs found for patient {target_patient} with label {target_label}")
        return

    print(f"Found {len(graph_list_patient)} image(s) for patient {target_patient} with label {target_label}")

    for idx, item in enumerate(graph_list_patient):
        graph_data = item['graph_data']
        original_filename = item['original_filename']
        
        label = str(graph_data.get('label', f'unknown_{idx}')).strip() 
        filename = f"combined_{label}.png"
        save_path = os.path.join(save_dir, filename)
        
        slice_name = graph_data.get('slice', 'unknown')
        title = f"Patient: {target_patient}, Slice: {slice_name}, Label: {label}"
        
        save_combined_mask_and_graph(graph_data, save_path, title)
        print(f"Saved: {filename}")

    print(f"\nImage saved to: {save_dir}")

# main block to save combined visualisations
if __name__ == "__main__":
    # define paths
    load_dir = "path/to/the/data/"
    save_dir = './combined_images_with_skeleton/'
    os.makedirs(save_dir, exist_ok=True)

    # load all graphs and keep track of filenames
    files = os.listdir(load_dir)
    graph_set_all = {}

    for j, file in enumerate(files):
        with open(os.path.join(load_dir, file), 'rb') as handle:
            graph_data = pickle.load(handle)
            graph_set_all[j] = {
                'graph_data': graph_data,
                'filename': file
            }

    # filter only graphs for this patient
    target_patient = 'E10615_MYH7'

    """
    # Commented out code below that saves all images
    graph_list_patient = []
    for i, data in graph_set_all.items():
        graph_data = data['graph_data']
        if graph_data['patient'] == target_patient:
            graph_list_patient.append({
                'graph_data': graph_data,
                'original_filename': data['filename']
            })

    print(f"Found {len(graph_list_patient)} images for patient {target_patient}")

    # save each combined visualisation
    for idx, item in enumerate(graph_list_patient):
        graph_data = item['graph_data']
        original_filename = item['original_filename']
        
        label = graph_data.get('label', f'unknown_{idx}')
        filename = f"combined_{label}.png"
        save_path = os.path.join(save_dir, filename)
        
        slice_name = graph_data.get('slice', 'unknown')
        title = f"Patient: {target_patient}, Slice: {slice_name}, Label: {label}"
        
        save_combined_mask_and_graph(graph_data, save_path, title)
        # print(f"Saved: {filename}")

    print(f"\nAll images saved to: {save_dir}")
    """

    target_label = input("Enter label: ")
    save_graph_by_label(graph_set_all, target_patient, target_label, save_dir)