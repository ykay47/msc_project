import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import pandas as pd
import os
from sklearn.metrics import silhouette_samples

# define colour schemes for clustering methods
kmedoids_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                   '#8c564b', '#e377c2', '#7f7f7f', "#b7b71f", '#17becf']
hierarchical_colors = ['#e74c3c', '#3498db', '#27ae60', '#8e44ad', '#f39c12', 
                       '#a0522d', '#d35400', "#7f8b8c", '#e91e63', '#34495e']

# map features to titles
feature_titles = {
    'area': 'Area',
    'density': 'Density',
    'num_holes': 'Number of Holes',
    'min_edge_weight': 'Minimum Edge Weight',
    'max_edge_weight': 'Maximum Edge Weight',
    'avg_edge_weight': 'Average Edge Weight',
    'min_shortest_path_weighted': 'Minimum Shortest Path',
    'max_shortest_path_weighted': 'Maximum Shortest Path',
    'avg_shortest_path_weighted': 'Average Shortest Path'
}

def plot_3d_scatter(df, color_by='slice_number', title='3D Tissue Distribution', save_path=None):
    # create 3d scatter plot
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(df['x_mm'], df['y_mm'], df['z_mm'], c=df[color_by], cmap='viridis', s=40, alpha=0.7)
    ax.set_xlabel('X Coordinate (mm)')
    ax.set_ylabel('Y Coordinate (mm)')
    ax.set_zlabel('Z Coordinate (mm)')
    ax.set_title(title)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, aspect=30)
    cbar.set_label('Slice Number')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_projections(df, color_by='slice_number', save_dir=None, prefix='', clustering_method='kmedoids', 
                    medoid_indices=None, labels=None):
    # create 2d projections with optional clustering colours
    colors = kmedoids_colors if clustering_method == 'kmedoids' else hierarchical_colors
    view_type = prefix.replace('_', ' ').title()
    
    # xy view
    fig_xy = plt.figure(figsize=(10, 8))
    ax_xy = fig_xy.add_subplot(111)
    if isinstance(color_by, str):
        scatter_xy = ax_xy.scatter(df['x_mm'], df['y_mm'], c=df[color_by], cmap='viridis', s=40, alpha=0.7)
        plt.colorbar(scatter_xy, ax=ax_xy)
    else:
        for i in np.unique(color_by):
            mask = color_by == i
            ax_xy.scatter(df.loc[mask, 'x_mm'], df.loc[mask, 'y_mm'], c=[colors[i % len(colors)]], s=40, alpha=0.7, label=f'Cluster {i+1}')
        
        # add medoid markers
        if medoid_indices is not None and labels is not None:
            medoid_coords = df.iloc[medoid_indices]
            for idx, medoid_idx in enumerate(medoid_indices):
                cluster_label = labels[medoid_idx]
                color = colors[cluster_label % len(colors)]
                ax_xy.scatter(medoid_coords.iloc[idx]['x_mm'], medoid_coords.iloc[idx]['y_mm'], 
                             marker='*', s=300, c=color, edgecolors='black', linewidth=3, zorder=10)
        
        ax_xy.legend()
    ax_xy.set_xlabel('X Coordinate (mm)')
    ax_xy.set_ylabel('Y Coordinate (mm)')
    ax_xy.set_title(f'X-Y View ({view_type})')
    ax_xy.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'{prefix}_xy_view.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # yz view
    fig_yz = plt.figure(figsize=(10, 8))
    ax_yz = fig_yz.add_subplot(111)
    if isinstance(color_by, str):
        scatter_yz = ax_yz.scatter(df['y_mm'], df['z_mm'], c=df[color_by], cmap='viridis', s=40, alpha=0.7)
        plt.colorbar(scatter_yz, ax=ax_yz)
    else:
        for i in np.unique(color_by):
            mask = color_by == i
            ax_yz.scatter(df.loc[mask, 'y_mm'], df.loc[mask, 'z_mm'], c=[colors[i % len(colors)]], s=40, alpha=0.7, label=f'Cluster {i+1}')
        
        # add medoid markers
        if medoid_indices is not None and labels is not None:
            medoid_coords = df.iloc[medoid_indices]
            for idx, medoid_idx in enumerate(medoid_indices):
                cluster_label = labels[medoid_idx]
                color = colors[cluster_label % len(colors)]
                ax_yz.scatter(medoid_coords.iloc[idx]['y_mm'], medoid_coords.iloc[idx]['z_mm'], 
                             marker='*', s=300, c=color, edgecolors='black', linewidth=3, zorder=10)
        
        ax_yz.legend()
    ax_yz.set_xlabel('Y Coordinate (mm)')
    ax_yz.set_ylabel('Z Coordinate (mm)')
    ax_yz.set_title(f'Y-Z View ({view_type})')
    ax_yz.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'{prefix}_yz_view.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # xz view
    fig_xz = plt.figure(figsize=(10, 8))
    ax_xz = fig_xz.add_subplot(111)
    if isinstance(color_by, str):
        scatter_xz = ax_xz.scatter(df['x_mm'], df['z_mm'], c=df[color_by], cmap='viridis', s=40, alpha=0.7)
        plt.colorbar(scatter_xz, ax=ax_xz)
    else:
        for i in np.unique(color_by):
            mask = color_by == i
            ax_xz.scatter(df.loc[mask, 'x_mm'], df.loc[mask, 'z_mm'], c=[colors[i % len(colors)]], s=40, alpha=0.7, label=f'Cluster {i+1}')
        
        # add medoid markers
        if medoid_indices is not None and labels is not None:
            medoid_coords = df.iloc[medoid_indices]
            for idx, medoid_idx in enumerate(medoid_indices):
                cluster_label = labels[medoid_idx]
                color = colors[cluster_label % len(colors)]
                ax_xz.scatter(medoid_coords.iloc[idx]['x_mm'], medoid_coords.iloc[idx]['z_mm'], 
                             marker='*', s=300, c=color, edgecolors='black', linewidth=3, zorder=10)
        
        ax_xz.legend()
    ax_xz.set_xlabel('X Coordinate (mm)')
    ax_xz.set_ylabel('Z Coordinate (mm)')
    ax_xz.set_title(f'X-Z View ({view_type})')
    ax_xz.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, f'{prefix}_xz_view.png'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_distributions(df, feature_cols, output_dir):
    # plot histograms for features with range in title
    n_features = len(feature_cols)
    plots_per_row = 3
    n_rows = (n_features + plots_per_row - 1) // plots_per_row
    for row in range(n_rows):
        start = row * plots_per_row
        end = min(start + plots_per_row, n_features)
        fig, axes = plt.subplots(1, end - start, figsize=(5 * (end - start), 4))
        if end - start == 1:
            axes = [axes]
        for idx, feature in enumerate(feature_cols[start:end]):
            axes[idx].hist(df[feature], bins=20, alpha=0.7, edgecolor='black')
            # include min and max in title
            min_val = df[feature].min()
            max_val = df[feature].max()
            axes[idx].set_title(f"{feature_titles.get(feature, feature)} (Min: {min_val:.2f}, Max: {max_val:.2f})")
            axes[idx].set_xlabel('Value')
            axes[idx].set_ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'feature_distributions_part_{row+1}.png'), dpi=300, bbox_inches='tight')
        plt.show()

def plot_scaled_features_summary(df, feature_cols, output_dir):
    # plot boxplots for scaled features
    n_features = len(feature_cols)
    plots_per_row = 3
    n_rows = (n_features + plots_per_row - 1) // plots_per_row
    
    for row in range(n_rows):
        start = row * plots_per_row
        end = min(start + plots_per_row, n_features)
        fig, axes = plt.subplots(1, end - start, figsize=(5 * (end - start), 6))
        if end - start == 1:
            axes = [axes]
        
        for idx, feature in enumerate(feature_cols[start:end]):
            scaled_feature = f"{feature}_scaled"
            if scaled_feature in df.columns:
                axes[idx].boxplot(df[scaled_feature], vert=True, patch_artist=True, 
                                 boxprops=dict(facecolor='#1f77b4', alpha=0.7, linewidth=2),
                                 medianprops=dict(linewidth=3), whiskerprops=dict(linewidth=2),
                                 capprops=dict(linewidth=2), flierprops=dict(marker='o', markersize=5))
                axes[idx].set_title(feature_titles.get(feature, feature.replace('_', ' ').title()))
                axes[idx].set_ylabel('Scaled Value (mm)')
                axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'scaled_features_boxplots_part_{row+1}.png'), dpi=300, bbox_inches='tight')
        plt.show()

def plot_3d_clusters(df, labels, medoid_indices, k, save_path=None, medoid_labels=None, clustering_method='kmedoids'):
    # 3d plot of clusters with medoids
    colors = kmedoids_colors if clustering_method == 'kmedoids' else hierarchical_colors
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    legend_labels = []
    
    # plot clusters
    for i in np.unique(labels):
        mask = labels == i
        color = colors[i % len(colors)]
        cluster_size = np.sum(mask)
        medoid_label = medoid_labels[i] if medoid_labels is not None else None
        legend_entry = f'Cluster {i+1} (n={cluster_size})' + (f' (Medoid: {medoid_label})' if medoid_label else '')
        ax.scatter(df.loc[mask, 'x_mm'], df.loc[mask, 'y_mm'], df.loc[mask, 'z_mm'], 
                   c=color, s=30, alpha=0.8, label=legend_entry)
        legend_labels.append(legend_entry)
    
    # plot medoids
    medoid_coords = df.iloc[medoid_indices][['x_mm', 'y_mm', 'z_mm']].values
    for idx, medoid_idx in enumerate(medoid_indices):
        cluster_label = labels[medoid_idx]
        color = colors[cluster_label % len(colors)]
        ax.scatter(medoid_coords[idx, 0], medoid_coords[idx, 1], medoid_coords[idx, 2], 
                   marker='*', s=500, color=color, edgecolors='black', linewidth=3, 
                   alpha=1.0, zorder=10)
    
    # add medoid labels to legend if provided
    if medoid_labels is not None:
        for i, label in enumerate(medoid_labels):
            legend_labels.append(f'M{i+1}: {label}')
    
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title(f'Clustering (k={k})')
    ax.legend(labels=legend_labels, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_silhouette_analysis(X, labels, k, save_path=None, clustering_method='kmedoids'):
    # plot silhouette analysis
    colors = kmedoids_colors if clustering_method == 'kmedoids' else hierarchical_colors
    silhouette_vals = silhouette_samples(X, labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    y_lower = 10
    for i in range(k):
        ith_cluster_silhouette_vals = silhouette_vals[labels == i]
        ith_cluster_silhouette_vals.sort()
        size_cluster_i = ith_cluster_silhouette_vals.shape[0]
        y_upper = y_lower + size_cluster_i
        color = colors[i % len(colors)]
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_vals,
                         facecolor=color, edgecolor=color, alpha=0.7)
        ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i+1))
        y_lower = y_upper + 10
    ax.set_xlabel("Silhouette Coefficient Values")
    ax.set_ylabel("Cluster Label")
    ax.axvline(x=np.mean(silhouette_vals), color="red", linestyle="--")
    ax.set_yticks([])
    ax.set_xlim([-0.1, 1])
    ax.set_title(f'Silhouette Plot for k={k}')
    ax.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_feature_boxplots(df, labels, k, features, save_path=None, clustering_method='kmedoids'):
    # boxplots for features by cluster
    colors = kmedoids_colors if clustering_method == 'kmedoids' else hierarchical_colors
    unscaled_features = [f.replace('_scaled', '') if f.endswith('_scaled') else f for f in features]
    unscaled_features = [f for f in unscaled_features if f in df.columns]
    n_features = len(unscaled_features)
    plots_per_row = 3
    n_rows = (n_features + plots_per_row - 1) // plots_per_row
    for row in range(n_rows):
        start = row * plots_per_row
        end = min(start + plots_per_row, n_features)
        fig, axes = plt.subplots(1, end - start, figsize=(5 * (end - start), 6))
        if end - start == 1:
            axes = [axes]
        for idx, feature in enumerate(unscaled_features[start:end]):
            ax = axes[idx]
            boxplot_data = [df[feature].values[labels == i] for i in range(k) if np.any(labels == i)]
            cluster_labels = [f'Cluster {i+1}' for i in range(k) if np.any(labels == i)]
            if boxplot_data:
                box_plot = ax.boxplot(boxplot_data, labels=cluster_labels, patch_artist=True,
                                      boxprops=dict(facecolor='#1f77b4', alpha=0.7, linewidth=2),
                                      medianprops=dict(linewidth=3), whiskerprops=dict(linewidth=2),
                                      capprops=dict(linewidth=2), flierprops=dict(marker='o', markersize=5))
                for patch_idx, patch in enumerate(box_plot['boxes']):
                    patch.set_facecolor(colors[patch_idx % len(colors)])
                    patch.set_alpha(0.7)
            ax.set_title(feature_titles.get(feature, feature.replace('_', ' ').title()))
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        if save_path:
            safe_path = save_path.replace('.png', f'_part_{row+1}.png')
            plt.savefig(safe_path, dpi=300, bbox_inches='tight')
        plt.show()