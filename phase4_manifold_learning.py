"""
Phase 4: Manifold Learning & Comparison

Applies multiple manifold learning algorithms to discover low-dimensional
structure in word embeddings:
1. UMAP (Uniform Manifold Approximation and Projection)
2. t-SNE (t-distributed Stochastic Neighbor Embedding)
3. Isomap (Isometric Mapping)
4. LLE (Locally Linear Embedding)
5. Laplacian Eigenmaps (Spectral Embedding)
6. MDS (Multidimensional Scaling)

Evaluates and compares:
- Neighborhood preservation (trustworthiness, continuity)
- Geodesic vs Euclidean distance preservation
- Visual quality of embeddings
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
import warnings
from time import time

from sklearn.manifold import (
    TSNE, Isomap, LocallyLinearEmbedding, 
    SpectralEmbedding, MDS
)
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData, prepare_manifold_data

# Try to import UMAP
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    print("Warning: UMAP not available")


# =============================================================================
# Manifold Learning Algorithms
# =============================================================================

def apply_umap(X: np.ndarray, n_components: int = 2, 
               n_neighbors: int = 15, min_dist: float = 0.1,
               metric: str = 'euclidean', random_state: int = 42) -> np.ndarray:
    """
    Apply UMAP dimensionality reduction.
    
    UMAP preserves both local and global structure through a
    fuzzy topological representation.
    """
    if not UMAP_AVAILABLE:
        raise ImportError("UMAP not installed")
    
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state
    )
    return reducer.fit_transform(X)


def apply_tsne(X: np.ndarray, n_components: int = 2,
               perplexity: float = 30, learning_rate: str = 'auto',
               random_state: int = 42) -> np.ndarray:
    """
    Apply t-SNE dimensionality reduction.
    
    t-SNE excels at preserving local neighborhood structure
    and revealing clusters.
    """
    # Adjust perplexity for small datasets
    perplexity = min(perplexity, (X.shape[0] - 1) / 3)
    
    reducer = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        learning_rate=learning_rate,
        random_state=random_state,
        init='pca'
    )
    return reducer.fit_transform(X)


def apply_isomap(X: np.ndarray, n_components: int = 2,
                 n_neighbors: int = 10) -> np.ndarray:
    """
    Apply Isomap dimensionality reduction.
    
    Isomap preserves geodesic distances by first constructing
    a neighborhood graph, then applying MDS.
    """
    n_neighbors = min(n_neighbors, X.shape[0] - 1)
    
    reducer = Isomap(
        n_components=n_components,
        n_neighbors=n_neighbors
    )
    return reducer.fit_transform(X)


def apply_lle(X: np.ndarray, n_components: int = 2,
              n_neighbors: int = 10, method: str = 'standard') -> np.ndarray:
    """
    Apply Locally Linear Embedding.
    
    LLE preserves local linear structure by reconstructing each
    point from its neighbors.
    """
    n_neighbors = min(n_neighbors, X.shape[0] - 1)
    
    reducer = LocallyLinearEmbedding(
        n_components=n_components,
        n_neighbors=n_neighbors,
        method=method,
        random_state=42
    )
    return reducer.fit_transform(X)


def apply_spectral(X: np.ndarray, n_components: int = 2,
                   n_neighbors: int = 10) -> np.ndarray:
    """
    Apply Spectral Embedding (Laplacian Eigenmaps).
    
    Uses the eigenvectors of the graph Laplacian to find
    a low-dimensional representation.
    """
    n_neighbors = min(n_neighbors, X.shape[0] - 1)
    
    reducer = SpectralEmbedding(
        n_components=n_components,
        n_neighbors=n_neighbors,
        random_state=42
    )
    return reducer.fit_transform(X)


def apply_mds(X: np.ndarray, n_components: int = 2,
              metric: bool = True) -> np.ndarray:
    """
    Apply Multidimensional Scaling.
    
    MDS tries to preserve pairwise distances in the
    low-dimensional space.
    """
    reducer = MDS(
        n_components=n_components,
        metric=metric,
        random_state=42,
        normalized_stress='auto'
    )
    return reducer.fit_transform(X)


# =============================================================================
# Quality Metrics
# =============================================================================

def trustworthiness(X_high: np.ndarray, X_low: np.ndarray, k: int = 10) -> float:
    """
    Compute trustworthiness score.
    
    Measures how well the k-nearest neighbors in the low-dimensional
    space match the neighbors in the high-dimensional space.
    High trustworthiness = local neighborhoods are preserved.
    
    Returns:
        Score in [0, 1], higher is better
    """
    n = X_high.shape[0]
    k = min(k, n - 1)
    
    # Find k-nearest neighbors in both spaces
    nn_high = NearestNeighbors(n_neighbors=k+1).fit(X_high)
    nn_low = NearestNeighbors(n_neighbors=k+1).fit(X_low)
    
    _, idx_high = nn_high.kneighbors(X_high)
    _, idx_low = nn_low.kneighbors(X_low)
    
    # Remove self from neighbors
    idx_high = idx_high[:, 1:]
    idx_low = idx_low[:, 1:]
    
    # Compute trustworthiness
    # Penalize points that are neighbors in low-D but not in high-D
    T = 0
    for i in range(n):
        high_neighbors = set(idx_high[i])
        for j, neighbor in enumerate(idx_low[i]):
            if neighbor not in high_neighbors:
                # Find rank of this point in high-D
                rank = np.where(np.argsort(pairwise_distances(X_high[i:i+1], X_high)[0]) == neighbor)[0][0]
                T += (rank - k)
    
    # Normalize
    if n * k * (2 * n - 3 * k - 1) > 0:
        T = 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * T
    else:
        T = 1.0
    
    return max(0, min(1, T))


def continuity(X_high: np.ndarray, X_low: np.ndarray, k: int = 10) -> float:
    """
    Compute continuity score.
    
    Measures how well the k-nearest neighbors in the high-dimensional
    space are preserved in the low-dimensional space.
    High continuity = no "tearing" of the manifold.
    
    Returns:
        Score in [0, 1], higher is better
    """
    n = X_high.shape[0]
    k = min(k, n - 1)
    
    # Find k-nearest neighbors in both spaces
    nn_high = NearestNeighbors(n_neighbors=k+1).fit(X_high)
    nn_low = NearestNeighbors(n_neighbors=k+1).fit(X_low)
    
    _, idx_high = nn_high.kneighbors(X_high)
    _, idx_low = nn_low.kneighbors(X_low)
    
    # Remove self from neighbors
    idx_high = idx_high[:, 1:]
    idx_low = idx_low[:, 1:]
    
    # Compute continuity
    # Penalize points that are neighbors in high-D but not in low-D
    C = 0
    for i in range(n):
        low_neighbors = set(idx_low[i])
        for j, neighbor in enumerate(idx_high[i]):
            if neighbor not in low_neighbors:
                # Find rank of this point in low-D
                rank = np.where(np.argsort(pairwise_distances(X_low[i:i+1], X_low)[0]) == neighbor)[0][0]
                C += (rank - k)
    
    # Normalize
    if n * k * (2 * n - 3 * k - 1) > 0:
        C = 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * C
    else:
        C = 1.0
    
    return max(0, min(1, C))


def neighborhood_preservation(X_high: np.ndarray, X_low: np.ndarray, 
                              k: int = 10) -> float:
    """
    Compute neighborhood preservation score.
    
    Fraction of k-nearest neighbors that are preserved.
    
    Returns:
        Score in [0, 1], higher is better
    """
    n = X_high.shape[0]
    k = min(k, n - 1)
    
    nn_high = NearestNeighbors(n_neighbors=k+1).fit(X_high)
    nn_low = NearestNeighbors(n_neighbors=k+1).fit(X_low)
    
    _, idx_high = nn_high.kneighbors(X_high)
    _, idx_low = nn_low.kneighbors(X_low)
    
    # Remove self
    idx_high = idx_high[:, 1:]
    idx_low = idx_low[:, 1:]
    
    # Count preserved neighbors
    preserved = 0
    for i in range(n):
        preserved += len(set(idx_high[i]) & set(idx_low[i]))
    
    return preserved / (n * k)


def distance_correlation(X_high: np.ndarray, X_low: np.ndarray) -> float:
    """
    Compute Pearson correlation between pairwise distances.
    
    Measures global distance preservation.
    
    Returns:
        Correlation coefficient in [-1, 1]
    """
    D_high = pairwise_distances(X_high).flatten()
    D_low = pairwise_distances(X_low).flatten()
    
    return np.corrcoef(D_high, D_low)[0, 1]


def compute_all_metrics(X_high: np.ndarray, X_low: np.ndarray, 
                       k: int = 10) -> Dict[str, float]:
    """Compute all quality metrics."""
    return {
        'trustworthiness': trustworthiness(X_high, X_low, k),
        'continuity': continuity(X_high, X_low, k),
        'neighborhood_preservation': neighborhood_preservation(X_high, X_low, k),
        'distance_correlation': distance_correlation(X_high, X_low)
    }


# =============================================================================
# Analysis Container
# =============================================================================

@dataclass
class ManifoldLearningResult:
    """Container for manifold learning results."""
    
    category: str
    n_samples: int
    original_dim: int
    target_dim: int
    
    # Embeddings from each method
    embeddings: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Quality metrics for each method
    metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Timing information
    timing: Dict[str, float] = field(default_factory=dict)
    
    # Best method
    best_method: str = ""
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "Manifold Learning Results",
            "=" * 60,
            f"Category: {self.category}",
            f"Samples: {self.n_samples}",
            f"Original dim: {self.original_dim} → Target dim: {self.target_dim}",
            "",
            "Quality Metrics by Method:",
            "-" * 60,
            f"{'Method':<15} {'Trust':>8} {'Cont':>8} {'NbrPres':>8} {'DistCorr':>8} {'Time':>8}",
            "-" * 60,
        ]
        
        for method in self.embeddings.keys():
            m = self.metrics.get(method, {})
            t = self.timing.get(method, 0)
            lines.append(
                f"{method:<15} "
                f"{m.get('trustworthiness', 0):>8.3f} "
                f"{m.get('continuity', 0):>8.3f} "
                f"{m.get('neighborhood_preservation', 0):>8.3f} "
                f"{m.get('distance_correlation', 0):>8.3f} "
                f"{t:>7.2f}s"
            )
        
        lines.append("-" * 60)
        lines.append(f"Best method: {self.best_method}")
        
        return '\n'.join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'original_dim': self.original_dim,
            'target_dim': self.target_dim,
            'metrics': self.metrics,
            'timing': self.timing,
            'best_method': self.best_method,
            'ranking': self.get_ranking()
        }
    
    def get_ranking(self) -> List[Tuple[str, float]]:
        """Rank methods by average metric score."""
        scores = []
        for method, metrics in self.metrics.items():
            # Average of all metrics (all are in [0,1] or [-1,1])
            avg = np.mean([
                metrics.get('trustworthiness', 0),
                metrics.get('continuity', 0),
                metrics.get('neighborhood_preservation', 0),
                (metrics.get('distance_correlation', 0) + 1) / 2  # Normalize to [0,1]
            ])
            scores.append((method, avg))
        return sorted(scores, key=lambda x: x[1], reverse=True)


def run_manifold_learning(data: ManifoldData,
                         target_dim: int = 2,
                         methods: Optional[List[str]] = None,
                         k_neighbors: int = 10,
                         verbose: bool = True) -> ManifoldLearningResult:
    """
    Run multiple manifold learning algorithms and compare results.
    
    Args:
        data: ManifoldData object with embeddings
        target_dim: Target dimensionality (2 or 3 for visualization)
        methods: List of methods to run. If None, runs all available.
        k_neighbors: Number of neighbors for metrics and algorithms
        verbose: Print progress
    
    Returns:
        ManifoldLearningResult with all embeddings and metrics
    """
    X = data.embeddings
    n_samples, original_dim = X.shape
    
    # Default methods
    if methods is None:
        methods = ['UMAP', 't-SNE', 'Isomap', 'LLE', 'Spectral', 'MDS']
    
    # Adjust k for small datasets
    k_neighbors = min(k_neighbors, n_samples - 1)
    
    result = ManifoldLearningResult(
        category=data.category,
        n_samples=n_samples,
        original_dim=original_dim,
        target_dim=target_dim
    )
    
    if verbose:
        print(f"\nRunning manifold learning for {data.category}")
        print(f"  Samples: {n_samples}, Dim: {original_dim} → {target_dim}")
        print(f"  Methods: {methods}")
        print("-" * 50)
    
    # Run each method
    for method in methods:
        if verbose:
            print(f"  {method}...", end=" ", flush=True)
        
        start_time = time()
        
        try:
            if method == 'UMAP':
                if UMAP_AVAILABLE:
                    embedding = apply_umap(X, n_components=target_dim, 
                                          n_neighbors=k_neighbors)
                else:
                    if verbose:
                        print("skipped (not installed)")
                    continue
                    
            elif method == 't-SNE':
                embedding = apply_tsne(X, n_components=target_dim)
                
            elif method == 'Isomap':
                embedding = apply_isomap(X, n_components=target_dim,
                                        n_neighbors=k_neighbors)
                
            elif method == 'LLE':
                embedding = apply_lle(X, n_components=target_dim,
                                     n_neighbors=k_neighbors)
                
            elif method == 'Spectral':
                embedding = apply_spectral(X, n_components=target_dim,
                                          n_neighbors=k_neighbors)
                
            elif method == 'MDS':
                embedding = apply_mds(X, n_components=target_dim)
                
            else:
                if verbose:
                    print(f"unknown method")
                continue
            
            elapsed = time() - start_time
            
            # Store embedding
            result.embeddings[method] = embedding
            result.timing[method] = elapsed
            
            # Compute metrics
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                metrics = compute_all_metrics(X, embedding, k=k_neighbors)
            result.metrics[method] = metrics
            
            if verbose:
                print(f"done ({elapsed:.2f}s, trust={metrics['trustworthiness']:.3f})")
                
        except Exception as e:
            if verbose:
                print(f"failed ({str(e)[:50]})")
            continue
    
    # Determine best method
    if result.metrics:
        ranking = result.get_ranking()
        result.best_method = ranking[0][0]
    
    return result


# =============================================================================
# Visualization
# =============================================================================

def plot_embeddings_comparison(result: ManifoldLearningResult,
                              words: List[str],
                              save_path: Optional[str] = None):
    """
    Plot all embeddings side by side for comparison.
    """
    methods = list(result.embeddings.keys())
    n_methods = len(methods)
    
    if n_methods == 0:
        print("No embeddings to plot")
        return
    
    # Determine grid size
    n_cols = min(3, n_methods)
    n_rows = (n_methods + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_methods == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(words)))
    
    for idx, method in enumerate(methods):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        
        embedding = result.embeddings[method]
        metrics = result.metrics.get(method, {})
        
        # Plot points
        ax.scatter(embedding[:, 0], embedding[:, 1], 
                  c=colors, s=80, alpha=0.7, edgecolors='white')
        
        # Add word labels
        for i, word in enumerate(words):
            ax.annotate(word, (embedding[i, 0], embedding[i, 1]),
                       fontsize=7, alpha=0.8,
                       xytext=(3, 3), textcoords='offset points')
        
        # Title with metrics
        trust = metrics.get('trustworthiness', 0)
        cont = metrics.get('continuity', 0)
        ax.set_title(f"{method}\nTrust: {trust:.3f}, Cont: {cont:.3f}", fontsize=11)
        ax.set_xlabel('Dim 1')
        ax.set_ylabel('Dim 2')
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for idx in range(n_methods, n_rows * n_cols):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'Manifold Learning Comparison: {result.category}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_metrics_comparison(result: ManifoldLearningResult,
                           save_path: Optional[str] = None):
    """
    Plot metrics comparison across methods.
    """
    methods = list(result.metrics.keys())
    n_methods = len(methods)
    
    if n_methods == 0:
        print("No metrics to plot")
        return
    
    metric_names = ['trustworthiness', 'continuity', 
                   'neighborhood_preservation', 'distance_correlation']
    metric_labels = ['Trustworthiness', 'Continuity', 
                    'Neighborhood\nPreservation', 'Distance\nCorrelation']
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    
    x = np.arange(n_methods)
    colors = plt.cm.Set2(np.linspace(0, 1, n_methods))
    
    for ax, metric_name, metric_label in zip(axes, metric_names, metric_labels):
        values = [result.metrics[m].get(metric_name, 0) for m in methods]
        bars = ax.bar(x, values, color=colors, edgecolor='black', alpha=0.8)
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=45, ha='right')
        ax.set_ylabel(metric_label)
        ax.set_ylim(0, 1.15)
        ax.axhline(0.9, color='green', linestyle='--', alpha=0.5, label='0.9')
        ax.axhline(0.7, color='orange', linestyle='--', alpha=0.5, label='0.7')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'Quality Metrics Comparison: {result.category}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_best_embedding(result: ManifoldLearningResult,
                       words: List[str],
                       save_path: Optional[str] = None):
    """
    Plot the best embedding with detailed annotations.
    """
    if not result.best_method:
        print("No best method determined")
        return
    
    method = result.best_method
    embedding = result.embeddings[method]
    metrics = result.metrics[method]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Color by word length as a simple feature
    word_lengths = np.array([len(w) for w in words])
    
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1],
                        c=word_lengths, cmap='viridis',
                        s=150, alpha=0.7, edgecolors='white', linewidth=1.5)
    
    # Add word labels
    for i, word in enumerate(words):
        ax.annotate(word, (embedding[i, 0], embedding[i, 1]),
                   fontsize=9, alpha=0.9,
                   xytext=(5, 5), textcoords='offset points',
                   fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Word Length', fontsize=10)
    
    # Metrics box
    metrics_text = (
        f"Trustworthiness: {metrics['trustworthiness']:.3f}\n"
        f"Continuity: {metrics['continuity']:.3f}\n"
        f"Nbr Preservation: {metrics['neighborhood_preservation']:.3f}\n"
        f"Distance Corr: {metrics['distance_correlation']:.3f}"
    )
    ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top', fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlabel('Dimension 1', fontsize=12)
    ax.set_ylabel('Dimension 2', fontsize=12)
    ax.set_title(f'Best Embedding: {method} ({result.category})', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_manifold_summary(result: ManifoldLearningResult,
                         words: List[str],
                         save_path: Optional[str] = None):
    """
    Create comprehensive manifold learning visualization.
    """
    methods = list(result.embeddings.keys())
    n_methods = len(methods)
    
    fig = plt.figure(figsize=(18, 12))
    
    # Top row: Best 3 embeddings
    best_3 = [m for m, _ in result.get_ranking()[:3]]
    
    for idx, method in enumerate(best_3):
        ax = fig.add_subplot(2, 3, idx + 1)
        embedding = result.embeddings[method]
        metrics = result.metrics[method]
        
        ax.scatter(embedding[:, 0], embedding[:, 1], 
                  c='steelblue', s=60, alpha=0.7, edgecolors='white')
        
        for i, word in enumerate(words):
            ax.annotate(word, (embedding[i, 0], embedding[i, 1]),
                       fontsize=6, alpha=0.7)
        
        rank = result.get_ranking()
        rank_idx = [m for m, _ in rank].index(method) + 1
        ax.set_title(f"#{rank_idx} {method}\n"
                    f"Trust: {metrics['trustworthiness']:.3f}, "
                    f"Cont: {metrics['continuity']:.3f}", fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Bottom left: Metrics radar chart (simplified as bar)
    ax4 = fig.add_subplot(2, 3, 4)
    metric_names = ['Trust', 'Cont', 'NbrPres', 'DistCorr']
    x = np.arange(len(metric_names))
    width = 0.8 / n_methods
    
    for i, method in enumerate(methods):
        m = result.metrics[method]
        values = [
            m.get('trustworthiness', 0),
            m.get('continuity', 0),
            m.get('neighborhood_preservation', 0),
            m.get('distance_correlation', 0)
        ]
        ax4.bar(x + i * width, values, width, label=method, alpha=0.8)
    
    ax4.set_xticks(x + width * (n_methods - 1) / 2)
    ax4.set_xticklabels(metric_names)
    ax4.set_ylabel('Score')
    ax4.set_title('Metrics by Method')
    ax4.legend(loc='upper right', fontsize=8)
    ax4.set_ylim(0, 1.1)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Bottom middle: Timing comparison
    ax5 = fig.add_subplot(2, 3, 5)
    times = [result.timing.get(m, 0) for m in methods]
    bars = ax5.barh(methods, times, color='steelblue', alpha=0.7)
    ax5.set_xlabel('Time (seconds)')
    ax5.set_title('Computation Time')
    for bar, t in zip(bars, times):
        ax5.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{t:.2f}s', va='center', fontsize=9)
    ax5.grid(True, alpha=0.3, axis='x')
    
    # Bottom right: Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    ranking = result.get_ranking()
    ranking_text = '\n'.join([f"  {i+1}. {m} ({s:.3f})" for i, (m, s) in enumerate(ranking)])
    
    summary_text = f"""
    MANIFOLD LEARNING SUMMARY
    {'='*45}
    
    Category: {result.category}
    Samples: {result.n_samples}
    Dimensions: {result.original_dim} → {result.target_dim}
    
    METHOD RANKING (by avg score):
    {'─'*45}
{ranking_text}
    
    {'='*45}
    BEST METHOD: {result.best_method}
    
    Interpretation:
    {_interpret_results(result)}
    """
    
    ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Manifold Learning Analysis: {result.category}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def _interpret_results(result: ManifoldLearningResult) -> str:
    """Generate interpretation of manifold learning results."""
    if not result.best_method:
        return "No successful embeddings"
    
    best = result.best_method
    metrics = result.metrics[best]
    trust = metrics.get('trustworthiness', 0)
    cont = metrics.get('continuity', 0)
    dist = metrics.get('distance_correlation', 0)
    
    interp = []
    
    if trust > 0.9:
        interp.append("Excellent local structure preservation")
    elif trust > 0.7:
        interp.append("Good local structure preservation")
    else:
        interp.append("Moderate local structure preservation")
    
    if dist > 0.8:
        interp.append("Strong global distance preservation")
    elif dist > 0.5:
        interp.append("Moderate global distance preservation")
    else:
        interp.append("Limited global distance preservation")
    
    # Method-specific insights
    if best == 'Isomap' and dist > 0.7:
        interp.append("→ Geodesic structure is meaningful")
    elif best == 't-SNE':
        interp.append("→ Cluster structure is prominent")
    elif best == 'UMAP':
        interp.append("→ Both local and global preserved")
    
    return '. '.join(interp) + '.'


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 4 analysis."""
    
    # Configuration
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    CATEGORY = "ground_mammal"
    TARGET_DIM = 2
    
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 4: MANIFOLD LEARNING")
    print("=" * 60)
    
    # Load Phase 1 data
    data_path = f"{RESULTS_DIR}/{CATEGORY}_embeddings.npz"
    
    if Path(data_path).exists():
        print(f"\nLoading prepared data from {data_path}")
        data = ManifoldData.load(data_path)
    else:
        print(f"\nNo prepared data found. Running Phase 1 first...")
        data = prepare_manifold_data(
            category=CATEGORY,
            dataset="bless",
            embedding_model="semantic",
            include_relations=True,
            data_dir=DATA_DIR
        )
        data.save(data_path)
    
    print(f"\n{data.summary()}")
    
    # Run manifold learning
    print("\n" + "=" * 60)
    print("RUNNING MANIFOLD LEARNING ALGORITHMS")
    print("=" * 60)
    
    result = run_manifold_learning(
        data,
        target_dim=TARGET_DIM,
        methods=['UMAP', 't-SNE', 'Isomap', 'LLE', 'Spectral', 'MDS'],
        k_neighbors=10,
        verbose=True
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(result.summary())
    
    # Save results
    result_path = f"{RESULTS_DIR}/{CATEGORY}_manifold.json"
    with open(result_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"\nSaved results to {result_path}")
    
    # Save embeddings
    emb_path = f"{RESULTS_DIR}/{CATEGORY}_manifold_embeddings.npz"
    np.savez(emb_path, **{m: e for m, e in result.embeddings.items()})
    print(f"Saved embeddings to {emb_path}")
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    plot_manifold_summary(result, data.words,
                         save_path=f"{RESULTS_DIR}/{CATEGORY}_manifold_summary.png")
    
    plot_embeddings_comparison(result, data.words,
                              save_path=f"{RESULTS_DIR}/{CATEGORY}_embeddings_comparison.png")
    
    plot_best_embedding(result, data.words,
                       save_path=f"{RESULTS_DIR}/{CATEGORY}_best_embedding.png")
    
    # Interpretation
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    
    best = result.best_method
    best_metrics = result.metrics.get(best, {})
    
    print(f"""
    Manifold Learning Analysis of {CATEGORY} embeddings:
    
    Best method: {best}
    - Trustworthiness: {best_metrics.get('trustworthiness', 0):.3f}
    - Continuity: {best_metrics.get('continuity', 0):.3f}
    - Neighborhood preservation: {best_metrics.get('neighborhood_preservation', 0):.3f}
    - Distance correlation: {best_metrics.get('distance_correlation', 0):.3f}
    
    {_interpret_results(result)}
    
    Key observations:
    - {'UMAP/Isomap win → data has meaningful geodesic structure' if best in ['UMAP', 'Isomap'] else ''}
    - {'t-SNE wins → data has strong cluster structure' if best == 't-SNE' else ''}
    - {'MDS wins → global distances are more important than local' if best == 'MDS' else ''}
    
    Connection to earlier phases:
    - Phase 2 found intrinsic dim ≈ 24
    - Phase 3 found trivial topology (contractible)
    - Phase 4 finds {best} best preserves the structure
    
    This suggests the word embedding manifold is a
    ~24-dimensional convex-like region that can be
    meaningfully visualized in 2D while preserving
    {'local neighborhoods' if best_metrics.get('trustworthiness', 0) > 0.8 else 'global structure'}.
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 4 COMPLETE")
    print("=" * 60)
    
    return result


if __name__ == "__main__":
    result = main()
