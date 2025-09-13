from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn_extra.cluster import KMedoids
from scipy.cluster.hierarchy import dendrogram, linkage
import numpy as np
import matplotlib.pyplot as plt

def kmedoids_clustering(X, k, df, n_runs=1):
    # run k-medoids multiple times and pick best based on silhouette score
    best_score = -1
    best_result = None
    for run in range(n_runs):
        # set random state for reproducibility across runs
        random_state = 24254673 * run
        
        # fit k-medoids model
        model = KMedoids(n_clusters=k, method='pam', metric='euclidean', init='k-medoids++', max_iter=300, random_state=random_state)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)

        # update best if score improves
        if score > best_score:
            best_score = score
            medoid_labels = df.iloc[model.medoid_indices_]['label'].values.tolist()
            
            # calculate extra metrics
            calinski_score = calinski_harabasz_score(X, labels)
            davies_bouldin = davies_bouldin_score(X, labels)
            wcss = np.sum([np.sum((X[labels == i] - X[model.medoid_indices_[i]])**2) for i in range(k) if len(X[labels == i]) > 0])
            
            best_result = {
                'labels': labels,
                'medoid_indices': model.medoid_indices_,
                'medoid_labels': medoid_labels,
                'silhouette_score': score,
                'calinski_harabasz_score': calinski_score,
                'davies_bouldin_score': davies_bouldin,
                'model': model,
                'wcss': wcss
            }
    return best_result

def elbow_method(X, df, k_range=(2, 11), n_runs=1):
    # perform elbow method for k-medoids across k range
    k_values = range(k_range[0], k_range[1])
    wcss_values = []
    sil_scores = []
    calinski_scores = []
    davies_bouldin_scores = []
    
    # loop over k values
    for k in k_values:
        print(f"Testing k={k} with {n_runs} runs...") 
        result = kmedoids_clustering(X, k, df, n_runs)
        wcss_values.append(result['wcss'])
        sil_scores.append(result['silhouette_score'])
        calinski_scores.append(result['calinski_harabasz_score'])
        davies_bouldin_scores.append(result['davies_bouldin_score'])
    
    return {
        'k_values': list(k_values), 
        'wcss_values': wcss_values, 
        'silhouette_scores': sil_scores,
        'calinski_harabasz_scores': calinski_scores,
        'davies_bouldin_scores': davies_bouldin_scores
    }

def plot_elbow_analysis(results, save_path=None):
    # create subplot grid for elbow plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    k_values = results['k_values']
    
    # plot wcss
    axes[0,0].plot(k_values, results['wcss_values'], 'bo-', linewidth=2, markersize=8)
    axes[0,0].set_xlabel('Number of clusters (k)')
    axes[0,0].set_ylabel('WCSS')
    axes[0,0].set_title('Elbow Method: WCSS vs k')
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].set_xticks(k_values)
    
    # plot silhouette score
    axes[0,1].plot(k_values, results['silhouette_scores'], 'ro-', linewidth=2, markersize=8)
    axes[0,1].set_xlabel('Number of clusters (k)')
    axes[0,1].set_ylabel('Silhouette Score')
    axes[0,1].set_title('Silhouette Score vs k')
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].set_xticks(k_values)
    
    # plot calinski-harabasz score
    axes[1,0].plot(k_values, results['calinski_harabasz_scores'], 'go-', linewidth=2, markersize=8)
    axes[1,0].set_xlabel('Number of clusters (k)')
    axes[1,0].set_ylabel('Calinski-Harabasz Score')
    axes[1,0].set_title('Calinski-Harabasz Score vs k')
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].set_xticks(k_values)
    
    # plot davies-bouldin score
    axes[1,1].plot(k_values, results['davies_bouldin_scores'], 'mo-', linewidth=2, markersize=8)
    axes[1,1].set_xlabel('Number of clusters (k)')
    axes[1,1].set_ylabel('Davies-Bouldin Score')
    axes[1,1].set_title('Davies-Bouldin Score vs k')
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].set_xticks(k_values)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    return fig

def plot_dendrogram(X, linkage_method='ward', save_path=None, cut_ks=None):
    # compute linkage matrix
    linkage_matrix = linkage(X, method=linkage_method)
    
    # plot dendrogram
    fig, ax = plt.subplots(figsize=(15, 6))
    dendrogram(
        linkage_matrix,
        ax=ax,
        truncate_mode='level',
        p=10,
        leaf_rotation=90,
        leaf_font_size=10,
        show_contracted=True,
        no_labels=True
    )
    ax.set_title(f'Dendrogram ({linkage_method} Linkage)')
    ax.set_ylabel('Distance')
    
    # add cut lines if k values are provided
    if cut_ks is not None:
        for k in cut_ks:
            # compute the threshold height that gives k clusters
            threshold = linkage_matrix[-(k-1), 2]
            ax.axhline(y=threshold, c='red', ls='--', lw=1,
                       label=f'k={k} cut at {threshold:.2f}')
    
    if cut_ks:
        ax.legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()
    
    return linkage_matrix

def perform_hierarchical_clustering(X, df, k, linkage_method='ward'):
    # fit agglomerative clustering model
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage_method)
    labels = model.fit_predict(X)
    silhouette = silhouette_score(X, labels)
    
    # find medoids for each cluster
    medoid_indices = []
    medoid_labels = []
    
    for i in range(k):
        cluster_mask = (labels == i)
        if np.any(cluster_mask):
            cluster_indices = df.index[cluster_mask].tolist()
            cluster_features = X[cluster_mask]
            
            # find medoid with min sum of distances
            min_sum_dist = float('inf')
            medoid_idx = None
            for idx, point_features in enumerate(cluster_features):
                sum_dist = np.sum(np.linalg.norm(cluster_features - point_features, axis=1))
                if sum_dist < min_sum_dist:
                    min_sum_dist = sum_dist
                    medoid_idx = cluster_indices[idx]
            medoid_indices.append(medoid_idx)
            medoid_labels.append(df.loc[medoid_idx, 'label'])
    
    return {
        'labels': labels,
        'medoid_indices': medoid_indices,
        'medoid_labels': medoid_labels,
        'silhouette_score': silhouette
    }