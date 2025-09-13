import os
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from data_loader import load_graphs, load_and_process_data
from feature_extractor import add_graph_features_to_df
from coordinate_utils import add_3d_coordinates, scale_xy_to_z_range, scale_features
from visualisation import plot_3d_scatter, plot_projections, plot_feature_distributions, plot_scaled_features_summary, plot_3d_clusters, plot_silhouette_analysis, plot_feature_boxplots
from clustering import elbow_method, plot_elbow_analysis, kmedoids_clustering, plot_dendrogram, perform_hierarchical_clustering
from crossing_edges import process_patient_graphs

load_dir = "path/to/the/data/"
output_dir = './analysis_results/'
os.makedirs(output_dir, exist_ok=True)

target_patient = 'E10615_MYH7'

# load data
graph_set = load_graphs(load_dir)
df_basic = load_and_process_data(load_dir, target_patient, exclude_crossings=True)

# extract features
df_features = add_graph_features_to_df(df_basic, target_patient)

# check for edge crossings
crossing_graphs = process_patient_graphs(load_dir=load_dir, patient_id=target_patient)
print(f"\nGraphs with edge crossings for patient {target_patient}: {crossing_graphs}")

# add coordinates without spread
print("\n=== Coordinates Without Random Z Spread ===")
df_no_spread = add_3d_coordinates(df_features.copy(), add_random_spread=False)
df_no_spread = scale_xy_to_z_range(df_no_spread)
print("\nPlotting 3D and projections without random Z spread:")
plot_3d_scatter(df_no_spread, title=f'3D View (No Spread) - {target_patient}', save_path=os.path.join(output_dir, '3d_no_spread.png'))
plot_projections(df_no_spread, save_dir=output_dir)

# add coordinates with spread
print("\n=== Coordinates With Random Z Spread ===")
df = add_3d_coordinates(df_features.copy(), add_random_spread=True)
df = scale_xy_to_z_range(df)
print("\nPlotting 3D and projections with random Z spread:")
plot_3d_scatter(df, title=f'3D View (With Spread) - {target_patient}', save_path=os.path.join(output_dir, '3d_with_spread.png'))
plot_projections(df, save_dir=output_dir)

# scale features
feature_cols = ['area', 'density', 'num_holes', 'min_edge_weight', 'max_edge_weight', 'avg_edge_weight',
                'min_shortest_path_weighted', 'max_shortest_path_weighted', 'avg_shortest_path_weighted']
df = scale_features(df, feature_cols)

# visualise features
print("\nPlotting feature distributions:")
plot_feature_distributions(df, feature_cols, output_dir)
print("\nPlotting scaled feature boxplots:")
plot_scaled_features_summary(df, feature_cols, output_dir)

# prepare feature matrix for clustering
selected_features = ['x_mm', 'y_mm', 'z_mm'] + [f + '_scaled' for f in feature_cols]
X = df[selected_features].values

print(f"\nClustering using {len(selected_features)} features: {selected_features}")
print(f"Feature matrix shape: {X.shape}")

# run k-medoids elbow method
print("\nRunning KMedoids elbow method...")
elbow_results = elbow_method(X, df)
print("\nPlotting KMedoids elbow analysis:")
plot_elbow_analysis(elbow_results, os.path.join(output_dir, 'elbow_kmedoids.png'))
best_k = 8  # change k here based on elbow plot
print(f"\nRunning KMedoids clustering with best k={best_k}...")
kmedoids_results = kmedoids_clustering(X, best_k, df, n_runs=10)
print(f"\nKMedoids clustering results (k={best_k}):")
print(f"Silhouette Score: {kmedoids_results['silhouette_score']:.3f}")
print(f"Medoid Labels: {kmedoids_results['medoid_labels']}")
print("\nPlotting KMedoids results:")
plot_3d_clusters(df, kmedoids_results['labels'], kmedoids_results['medoid_indices'], best_k, os.path.join(output_dir, '3d_clusters_kmedoids.png'), medoid_labels=kmedoids_results['medoid_labels'], clustering_method='kmedoids')

plot_projections(df, color_by=kmedoids_results['labels'], save_dir=output_dir, prefix='kmedoids', 
                clustering_method='kmedoids', medoid_indices=kmedoids_results['medoid_indices'], 
                labels=kmedoids_results['labels'])

plot_silhouette_analysis(X, kmedoids_results['labels'], best_k, os.path.join(output_dir, 'silhouette_kmedoids.png'), clustering_method='kmedoids')
plot_feature_boxplots(df, kmedoids_results['labels'], best_k, selected_features, os.path.join(output_dir, 'feature_boxplots_kmedoids.png'), clustering_method='kmedoids')

# run hierarchical clustering
print("\nPlotting dendrogram for hierarchical clustering...")
linkage_matrix = plot_dendrogram(X, save_path=os.path.join(output_dir, 'dendrogram.png'), cut_ks=[3, 7])
hierarchical_k = 7  # change k here for hierarchical clustering
print(f"\nPerforming hierarchical clustering with k={hierarchical_k} using medoid representatives...")
hierarchical_results = perform_hierarchical_clustering(X, df, hierarchical_k)
print(f"\nHierarchical clustering results (k={hierarchical_k}):")
print(f"Silhouette Score: {hierarchical_results['silhouette_score']:.3f}")
print(f"Medoid Representative Labels: {hierarchical_results['medoid_labels']}")

print("\nPlotting Hierarchical clustering results with medoid representatives:")
plot_3d_clusters(df, hierarchical_results['labels'], hierarchical_results['medoid_indices'], hierarchical_k, os.path.join(output_dir, '3d_clusters_hierarchical_medoids.png'), medoid_labels=hierarchical_results['medoid_labels'], clustering_method='hierarchical')

plot_projections(df, color_by=hierarchical_results['labels'], save_dir=output_dir, prefix='hierarchical_medoids', 
                clustering_method='hierarchical', medoid_indices=hierarchical_results['medoid_indices'], 
                labels=hierarchical_results['labels'])

plot_silhouette_analysis(X, hierarchical_results['labels'], hierarchical_k, os.path.join(output_dir, 'silhouette_hierarchical_medoids.png'), clustering_method='hierarchical')
plot_feature_boxplots(df, hierarchical_results['labels'], hierarchical_k, selected_features, os.path.join(output_dir, 'feature_boxplots_hierarchical_medoids.png'), clustering_method='hierarchical')

# save final dataframe
df['kmedoids_cluster'] = kmedoids_results['labels']
df['hierarchical_cluster'] = hierarchical_results['labels']
df.to_csv(os.path.join(output_dir, 'features_with_clusters.csv'), index=False)

print(f"\nResults saved to {output_dir}")
print(f"Total features used for clustering: {len(selected_features)}")
print(f"KMedoids silhouette score: {kmedoids_results['silhouette_score']:.3f}")
print(f"Hierarchical silhouette score: {hierarchical_results['silhouette_score']:.3f}")
