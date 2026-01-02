"""
Phase 3: Topological Analysis via Persistent Homology

Analyzes the topological structure of the word embedding manifold:
1. Persistent Homology computation (Ripser)
2. Betti numbers (connected components, loops, voids)
3. Persistence diagrams and barcodes
4. Topological feature analysis

The goal is to detect: Are there loops? Voids? What's the global shape?
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
from scipy.spatial.distance import pdist, squareform
from sklearn.neighbors import NearestNeighbors

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData, prepare_manifold_data

# Try to import ripser, fall back to custom implementation if unavailable
try:
    from ripser import ripser
    from persim import plot_diagrams, bottleneck, sliced_wasserstein
    RIPSER_AVAILABLE = True
except ImportError:
    RIPSER_AVAILABLE = False
    print("Warning: ripser not available. Using simplified homology analysis.")


# =============================================================================
# Persistent Homology Computation
# =============================================================================

def compute_persistence(X: np.ndarray, max_dim: int = 2, 
                       max_edge_length: float = np.inf,
                       n_samples: Optional[int] = None) -> Dict[str, Any]:
    """
    Compute persistent homology of point cloud data.
    
    Args:
        X: (n_samples, n_features) data matrix
        max_dim: Maximum homology dimension to compute (0, 1, 2)
        max_edge_length: Maximum edge length for Rips complex
        n_samples: Subsample to this many points if set
    
    Returns:
        Dictionary with persistence diagrams and metadata
    """
    # Subsample if requested (for computational efficiency)
    if n_samples is not None and n_samples < X.shape[0]:
        indices = np.random.choice(X.shape[0], n_samples, replace=False)
        X_sub = X[indices]
    else:
        X_sub = X
        indices = np.arange(X.shape[0])
    
    if RIPSER_AVAILABLE:
        # Use ripser for efficient computation
        result = ripser(X_sub, maxdim=max_dim, thresh=max_edge_length)
        diagrams = result['dgms']
        
        return {
            'diagrams': diagrams,
            'n_points': X_sub.shape[0],
            'max_dim': max_dim,
            'indices': indices,
            'method': 'ripser'
        }
    else:
        # Fallback: simplified Vietoris-Rips for H0 only
        return _compute_persistence_simple(X_sub, max_dim)


def _compute_persistence_simple(X: np.ndarray, max_dim: int = 1) -> Dict[str, Any]:
    """
    Simplified persistence computation (H0 only via union-find).
    Used as fallback when ripser is unavailable.
    """
    n = X.shape[0]
    
    # Compute pairwise distances
    D = squareform(pdist(X))
    
    # Get sorted edges
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            edges.append((D[i,j], i, j))
    edges.sort()
    
    # Union-Find for H0 (connected components)
    parent = list(range(n))
    rank = [0] * n
    
    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px == py:
            return False
        if rank[px] < rank[py]:
            px, py = py, px
        parent[py] = px
        if rank[px] == rank[py]:
            rank[px] += 1
        return True
    
    # Track birth/death of components
    births = [0.0] * n  # All points born at 0
    deaths = [np.inf] * n
    
    for dist, i, j in edges:
        pi, pj = find(i), find(j)
        if pi != pj:
            # Merge: younger component dies
            if births[pi] >= births[pj]:
                deaths[pi] = dist
            else:
                deaths[pj] = dist
            union(i, j)
    
    # Build H0 diagram
    h0_diagram = []
    seen_roots = set()
    for i in range(n):
        root = find(i)
        if root not in seen_roots:
            seen_roots.add(root)
            if deaths[root] == np.inf:
                h0_diagram.append([births[root], np.inf])
            elif deaths[root] > births[root]:
                h0_diagram.append([births[root], deaths[root]])
    
    # For the essential class (last remaining component)
    # Keep only one infinite bar
    finite_bars = [b for b in h0_diagram if b[1] != np.inf]
    infinite_bars = [[0.0, np.inf]]  # One essential class
    
    h0_diagram = np.array(finite_bars + infinite_bars)
    
    # Empty diagrams for H1, H2 (can't compute without full algorithm)
    diagrams = [h0_diagram]
    for d in range(1, max_dim + 1):
        diagrams.append(np.array([]).reshape(0, 2))
    
    return {
        'diagrams': diagrams,
        'n_points': X.shape[0],
        'max_dim': max_dim,
        'indices': np.arange(X.shape[0]),
        'method': 'simple_union_find'
    }


def compute_betti_numbers(diagrams: List[np.ndarray], 
                         threshold: float) -> List[int]:
    """
    Compute Betti numbers at a given filtration threshold.
    
    Betti_k = number of k-dimensional features alive at threshold
    - Betti_0: connected components
    - Betti_1: loops/tunnels
    - Betti_2: voids/cavities
    
    Args:
        diagrams: List of persistence diagrams [H0, H1, H2, ...]
        threshold: Filtration value to compute Betti numbers at
    
    Returns:
        List of Betti numbers [β0, β1, β2, ...]
    """
    betti = []
    for dgm in diagrams:
        if len(dgm) == 0:
            betti.append(0)
        else:
            # Count features born before threshold and dying after
            alive = np.sum((dgm[:, 0] <= threshold) & (dgm[:, 1] > threshold))
            betti.append(int(alive))
    return betti


def compute_betti_curve(diagrams: List[np.ndarray], 
                       n_points: int = 100) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Compute Betti numbers across the full filtration range.
    
    Returns:
        thresholds: Array of threshold values
        betti_curves: List of arrays, one per homology dimension
    """
    # Determine filtration range
    all_values = []
    for dgm in diagrams:
        if len(dgm) > 0:
            all_values.extend(dgm[:, 0].tolist())
            finite_deaths = dgm[dgm[:, 1] != np.inf, 1]
            all_values.extend(finite_deaths.tolist())
    
    if not all_values:
        return np.array([0, 1]), [np.array([1, 1])]
    
    t_min, t_max = min(all_values), max(all_values)
    if t_min == t_max:
        t_max = t_min + 1
    
    thresholds = np.linspace(t_min, t_max * 1.1, n_points)
    
    betti_curves = []
    for dgm in diagrams:
        curve = []
        for t in thresholds:
            if len(dgm) == 0:
                curve.append(0)
            else:
                alive = np.sum((dgm[:, 0] <= t) & (dgm[:, 1] > t))
                curve.append(alive)
        betti_curves.append(np.array(curve))
    
    return thresholds, betti_curves


def persistence_statistics(diagrams: List[np.ndarray]) -> Dict[str, Any]:
    """
    Compute statistics from persistence diagrams.
    """
    stats = {}
    
    for dim, dgm in enumerate(diagrams):
        dim_stats = {
            'n_features': len(dgm),
            'n_essential': 0,
            'n_finite': 0,
            'lifetimes': [],
            'mean_lifetime': 0,
            'max_lifetime': 0,
            'total_persistence': 0
        }
        
        if len(dgm) > 0:
            # Separate finite and essential (infinite death) features
            finite_mask = dgm[:, 1] != np.inf
            dim_stats['n_finite'] = int(np.sum(finite_mask))
            dim_stats['n_essential'] = int(np.sum(~finite_mask))
            
            if dim_stats['n_finite'] > 0:
                finite_dgm = dgm[finite_mask]
                lifetimes = finite_dgm[:, 1] - finite_dgm[:, 0]
                dim_stats['lifetimes'] = lifetimes.tolist()
                dim_stats['mean_lifetime'] = float(np.mean(lifetimes))
                dim_stats['max_lifetime'] = float(np.max(lifetimes))
                dim_stats['total_persistence'] = float(np.sum(lifetimes))
        
        stats[f'H{dim}'] = dim_stats
    
    return stats


def find_significant_features(diagrams: List[np.ndarray], 
                             percentile: float = 90) -> Dict[int, List[Tuple[float, float]]]:
    """
    Identify topologically significant features (long-lived).
    
    Args:
        diagrams: Persistence diagrams
        percentile: Percentile threshold for significance
    
    Returns:
        Dictionary mapping dimension to list of (birth, death) pairs
    """
    significant = {}
    
    for dim, dgm in enumerate(diagrams):
        if len(dgm) == 0:
            significant[dim] = []
            continue
        
        # Get finite lifetimes
        finite_mask = dgm[:, 1] != np.inf
        if not np.any(finite_mask):
            # All essential - include them
            significant[dim] = [(b, d) for b, d in dgm]
            continue
        
        lifetimes = dgm[finite_mask, 1] - dgm[finite_mask, 0]
        
        if len(lifetimes) == 0:
            significant[dim] = [(b, d) for b, d in dgm if d == np.inf]
            continue
        
        threshold = np.percentile(lifetimes, percentile)
        
        sig_features = []
        for birth, death in dgm:
            if death == np.inf or (death - birth) >= threshold:
                sig_features.append((float(birth), float(death)))
        
        significant[dim] = sig_features
    
    return significant


# =============================================================================
# Analysis Container
# =============================================================================

@dataclass
class TopologicalAnalysisResult:
    """Container for topological analysis results."""
    
    category: str
    n_samples: int
    n_analyzed: int  # May be subsampled
    
    # Raw persistence data
    diagrams: List[np.ndarray] = field(default_factory=list)
    method: str = ""
    
    # Derived statistics
    betti_at_median: List[int] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    significant_features: Dict[int, List] = field(default_factory=dict)
    
    # Betti curves
    thresholds: np.ndarray = field(default_factory=lambda: np.array([]))
    betti_curves: List[np.ndarray] = field(default_factory=list)
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "Topological Analysis Results",
            "=" * 50,
            f"Category: {self.category}",
            f"Points analyzed: {self.n_analyzed} / {self.n_samples}",
            f"Method: {self.method}",
            "",
            "Betti Numbers (at connection scale):",
            "-" * 50,
        ]
        
        for i, b in enumerate(self.betti_at_median):
            names = ['connected components', 'loops/cycles', 'voids/cavities']
            name = names[i] if i < len(names) else f'{i}-dim features'
            lines.append(f"  β{i} = {b:3d}  ({name})")
        
        lines.append("")
        lines.append("Persistence Statistics:")
        lines.append("-" * 50)
        
        for dim_name, dim_stats in self.statistics.items():
            lines.append(f"  {dim_name}:")
            lines.append(f"    Total features: {dim_stats['n_features']}")
            lines.append(f"    Essential (∞): {dim_stats['n_essential']}")
            lines.append(f"    Finite: {dim_stats['n_finite']}")
            if dim_stats['n_finite'] > 0:
                lines.append(f"    Mean lifetime: {dim_stats['mean_lifetime']:.4f}")
                lines.append(f"    Max lifetime: {dim_stats['max_lifetime']:.4f}")
        
        lines.append("")
        lines.append("Significant Features (top 10%):")
        lines.append("-" * 50)
        
        for dim, features in self.significant_features.items():
            lines.append(f"  H{dim}: {len(features)} significant features")
        
        return '\n'.join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'n_analyzed': self.n_analyzed,
            'method': self.method,
            'betti_at_median': self.betti_at_median,
            'statistics': self.statistics,
            'significant_features': {str(k): v for k, v in self.significant_features.items()},
            'interpretation': self.interpret()
        }
    
    def interpret(self) -> str:
        """Generate interpretation of results."""
        interp = []
        
        # H0 interpretation
        h0_stats = self.statistics.get('H0', {})
        n_components = self.betti_at_median[0] if self.betti_at_median else 1
        if n_components == 1:
            interp.append("The data forms a single connected component.")
        else:
            interp.append(f"The data has {n_components} distinct clusters at median scale.")
        
        # H1 interpretation
        if len(self.betti_at_median) > 1:
            n_loops = self.betti_at_median[1]
            h1_stats = self.statistics.get('H1', {})
            if n_loops == 0:
                interp.append("No significant loops detected - the manifold is simply connected.")
            else:
                interp.append(f"Detected {n_loops} loop(s) - the manifold has non-trivial 1D topology.")
                if h1_stats.get('max_lifetime', 0) > 0:
                    interp.append(f"  Longest loop persists for {h1_stats['max_lifetime']:.4f} units.")
        
        # H2 interpretation
        if len(self.betti_at_median) > 2:
            n_voids = self.betti_at_median[2]
            if n_voids > 0:
                interp.append(f"Detected {n_voids} void(s) - possible sphere-like or toroidal structure.")
        
        return ' '.join(interp)


def analyze_topology(data: ManifoldData, 
                    max_dim: int = 2,
                    subsample: Optional[int] = None,
                    verbose: bool = True) -> TopologicalAnalysisResult:
    """
    Run full topological analysis on embedding data.
    
    Args:
        data: ManifoldData object with embeddings
        max_dim: Maximum homology dimension (0, 1, 2)
        subsample: Number of points to subsample (None for all)
        verbose: Print progress
    
    Returns:
        TopologicalAnalysisResult with all analysis
    """
    X = data.embeddings
    n_samples = X.shape[0]
    
    # Determine subsampling
    if subsample is None:
        subsample = min(n_samples, 100)  # Default limit for efficiency
    
    if verbose:
        print(f"\nAnalyzing topology for {data.category}")
        print(f"  Samples: {n_samples}, Using: {min(subsample, n_samples)}")
        print(f"  Max dimension: H{max_dim}")
        print("-" * 50)
    
    # Compute persistence
    if verbose:
        print("  Computing persistent homology...", end=" ")
    
    persistence_result = compute_persistence(X, max_dim=max_dim, n_samples=subsample)
    diagrams = persistence_result['diagrams']
    
    if verbose:
        print(f"done ({persistence_result['method']})")
    
    # Compute statistics
    if verbose:
        print("  Computing statistics...", end=" ")
    
    stats = persistence_statistics(diagrams)
    
    # Compute Betti curves
    thresholds, betti_curves = compute_betti_curve(diagrams)
    
    # Find scale where data becomes connected (β₀ = 1)
    # This is more meaningful than arbitrary median
    if len(betti_curves) > 0 and len(betti_curves[0]) > 0:
        connected_idx = np.where(betti_curves[0] == 1)[0]
        if len(connected_idx) > 0:
            meaningful_idx = connected_idx[0]  # First time β₀ = 1
        else:
            meaningful_idx = len(thresholds) - 1  # Use max if never connects
        meaningful_threshold = thresholds[meaningful_idx]
    else:
        meaningful_idx = len(thresholds) // 2
        meaningful_threshold = thresholds[meaningful_idx]
    
    betti_at_meaningful = compute_betti_numbers(diagrams, meaningful_threshold)
    
    # Also compute at median for comparison
    median_idx = len(thresholds) // 2
    median_threshold = thresholds[median_idx]
    betti_at_median = compute_betti_numbers(diagrams, median_threshold)
    
    if verbose:
        print("done")
        print(f"  At connection scale (ε={meaningful_threshold:.4f}): β = {betti_at_meaningful}")
        print(f"  At median scale (ε={median_threshold:.4f}): β = {betti_at_median}")
    
    # Find significant features
    if verbose:
        print("  Finding significant features...", end=" ")
    
    significant = find_significant_features(diagrams, percentile=90)
    
    if verbose:
        print("done")
    
    # Create result object
    result = TopologicalAnalysisResult(
        category=data.category,
        n_samples=n_samples,
        n_analyzed=persistence_result['n_points'],
        diagrams=diagrams,
        method=persistence_result['method'],
        betti_at_median=betti_at_meaningful,  # Use meaningful scale
        statistics=stats,
        significant_features=significant,
        thresholds=thresholds,
        betti_curves=betti_curves
    )
    
    return result


# =============================================================================
# Visualization
# =============================================================================

def plot_persistence_diagrams(result: TopologicalAnalysisResult,
                             save_path: Optional[str] = None):
    """
    Plot persistence diagrams for all homology dimensions.
    """
    n_dims = len(result.diagrams)
    
    fig, axes = plt.subplots(1, n_dims, figsize=(5*n_dims, 5))
    if n_dims == 1:
        axes = [axes]
    
    colors = ['steelblue', 'darkorange', 'forestgreen']
    
    for dim, (ax, dgm) in enumerate(zip(axes, result.diagrams)):
        if len(dgm) == 0:
            ax.text(0.5, 0.5, 'No features', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=12)
            ax.set_title(f'H{dim} Persistence Diagram')
            continue
        
        # Separate finite and infinite points
        finite_mask = dgm[:, 1] != np.inf
        finite = dgm[finite_mask]
        infinite = dgm[~finite_mask]
        
        # Determine plot range
        all_finite = dgm[finite_mask].flatten() if np.any(finite_mask) else np.array([0, 1])
        max_val = np.max(all_finite) * 1.1 if len(all_finite) > 0 else 1
        
        # Plot diagonal
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)
        
        # Plot finite points
        if len(finite) > 0:
            ax.scatter(finite[:, 0], finite[:, 1], 
                      c=colors[dim % len(colors)], s=50, alpha=0.7, 
                      edgecolors='white', linewidth=0.5,
                      label=f'Finite ({len(finite)})')
        
        # Plot infinite points (at top of plot)
        if len(infinite) > 0:
            ax.scatter(infinite[:, 0], [max_val * 0.95] * len(infinite),
                      c=colors[dim % len(colors)], s=100, alpha=0.7,
                      marker='^', edgecolors='white', linewidth=0.5,
                      label=f'Essential ({len(infinite)})')
        
        ax.set_xlabel('Birth')
        ax.set_ylabel('Death')
        ax.set_title(f'H{dim} Persistence Diagram')
        ax.set_xlim(-0.02 * max_val, max_val)
        ax.set_ylim(-0.02 * max_val, max_val * 1.05)
        ax.legend(loc='lower right')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Persistence Diagrams: {result.category}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_barcodes(result: TopologicalAnalysisResult,
                 save_path: Optional[str] = None):
    """
    Plot persistence barcodes.
    """
    n_dims = len(result.diagrams)
    
    fig, axes = plt.subplots(n_dims, 1, figsize=(12, 3*n_dims))
    if n_dims == 1:
        axes = [axes]
    
    colors = ['steelblue', 'darkorange', 'forestgreen']
    
    for dim, (ax, dgm) in enumerate(zip(axes, result.diagrams)):
        if len(dgm) == 0:
            ax.text(0.5, 0.5, 'No features', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_ylabel(f'H{dim}')
            continue
        
        # Sort by birth time
        sorted_idx = np.argsort(dgm[:, 0])
        dgm_sorted = dgm[sorted_idx]
        
        # Determine max death for infinite bars
        finite_deaths = dgm_sorted[dgm_sorted[:, 1] != np.inf, 1]
        max_death = np.max(finite_deaths) * 1.2 if len(finite_deaths) > 0 else 1
        
        # Plot bars
        for i, (birth, death) in enumerate(dgm_sorted):
            if death == np.inf:
                death = max_death
                ax.plot([birth, death], [i, i], color=colors[dim % len(colors)], 
                       linewidth=2, alpha=0.7)
                ax.scatter([death], [i], marker='>', color=colors[dim % len(colors)], s=30)
            else:
                ax.plot([birth, death], [i, i], color=colors[dim % len(colors)],
                       linewidth=2, alpha=0.7)
        
        ax.set_ylabel(f'H{dim}\n({len(dgm)} features)')
        ax.set_xlim(-0.02 * max_death, max_death)
        ax.set_ylim(-1, len(dgm))
        ax.grid(True, alpha=0.3, axis='x')
    
    axes[-1].set_xlabel('Filtration Value')
    plt.suptitle(f'Persistence Barcodes: {result.category}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_betti_curves(result: TopologicalAnalysisResult,
                     save_path: Optional[str] = None):
    """
    Plot Betti number curves across filtration.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['steelblue', 'darkorange', 'forestgreen']
    labels = ['β₀ (components)', 'β₁ (loops)', 'β₂ (voids)']
    
    for dim, curve in enumerate(result.betti_curves):
        ax.plot(result.thresholds, curve, color=colors[dim % len(colors)],
               linewidth=2, label=labels[dim] if dim < len(labels) else f'β{dim}')
    
    # Mark median threshold
    median_idx = len(result.thresholds) // 2
    ax.axvline(result.thresholds[median_idx], color='red', linestyle='--', 
               alpha=0.5, label='Median threshold')
    
    ax.set_xlabel('Filtration Value (ε)')
    ax.set_ylabel('Betti Number')
    ax.set_title(f'Betti Curves: {result.category}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_topological_summary(result: TopologicalAnalysisResult,
                            save_path: Optional[str] = None):
    """
    Create comprehensive topological analysis visualization.
    """
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Persistence diagram for H0
    ax1 = fig.add_subplot(2, 3, 1)
    dgm = result.diagrams[0] if len(result.diagrams) > 0 else np.array([])
    if len(dgm) > 0:
        finite_mask = dgm[:, 1] != np.inf
        finite = dgm[finite_mask]
        infinite = dgm[~finite_mask]
        max_val = np.max(dgm[finite_mask].flatten()) * 1.1 if np.any(finite_mask) else 1
        
        ax1.plot([0, max_val], [0, max_val], 'k--', alpha=0.3)
        if len(finite) > 0:
            ax1.scatter(finite[:, 0], finite[:, 1], c='steelblue', s=40, alpha=0.7)
        if len(infinite) > 0:
            ax1.scatter(infinite[:, 0], [max_val * 0.95] * len(infinite),
                       c='steelblue', s=80, marker='^', alpha=0.7)
    ax1.set_xlabel('Birth')
    ax1.set_ylabel('Death')
    ax1.set_title('H₀ Persistence (Components)')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    
    # 2. Persistence diagram for H1
    ax2 = fig.add_subplot(2, 3, 2)
    dgm = result.diagrams[1] if len(result.diagrams) > 1 else np.array([])
    if len(dgm) > 0:
        finite_mask = dgm[:, 1] != np.inf
        finite = dgm[finite_mask]
        infinite = dgm[~finite_mask]
        max_val = np.max(dgm[finite_mask].flatten()) * 1.1 if np.any(finite_mask) else 1
        
        ax2.plot([0, max_val], [0, max_val], 'k--', alpha=0.3)
        if len(finite) > 0:
            ax2.scatter(finite[:, 0], finite[:, 1], c='darkorange', s=40, alpha=0.7)
        if len(infinite) > 0:
            ax2.scatter(infinite[:, 0], [max_val * 0.95] * len(infinite),
                       c='darkorange', s=80, marker='^', alpha=0.7)
    else:
        ax2.text(0.5, 0.5, 'No H₁ features', ha='center', va='center', transform=ax2.transAxes)
    ax2.set_xlabel('Birth')
    ax2.set_ylabel('Death')
    ax2.set_title('H₁ Persistence (Loops)')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    
    # 3. Persistence diagram for H2
    ax3 = fig.add_subplot(2, 3, 3)
    dgm = result.diagrams[2] if len(result.diagrams) > 2 else np.array([])
    if len(dgm) > 0:
        finite_mask = dgm[:, 1] != np.inf
        finite = dgm[finite_mask]
        max_val = np.max(dgm[finite_mask].flatten()) * 1.1 if np.any(finite_mask) else 1
        
        ax3.plot([0, max_val], [0, max_val], 'k--', alpha=0.3)
        if len(finite) > 0:
            ax3.scatter(finite[:, 0], finite[:, 1], c='forestgreen', s=40, alpha=0.7)
    else:
        ax3.text(0.5, 0.5, 'No H₂ features', ha='center', va='center', transform=ax3.transAxes)
    ax3.set_xlabel('Birth')
    ax3.set_ylabel('Death')
    ax3.set_title('H₂ Persistence (Voids)')
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    
    # 4. Betti curves
    ax4 = fig.add_subplot(2, 3, 4)
    colors = ['steelblue', 'darkorange', 'forestgreen']
    labels = ['β₀', 'β₁', 'β₂']
    for dim, curve in enumerate(result.betti_curves):
        ax4.plot(result.thresholds, curve, color=colors[dim % len(colors)],
                linewidth=2, label=labels[dim] if dim < len(labels) else f'β{dim}')
    ax4.set_xlabel('Filtration Value')
    ax4.set_ylabel('Betti Number')
    ax4.set_title('Betti Curves')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Lifetime distributions
    ax5 = fig.add_subplot(2, 3, 5)
    for dim, (dgm, color) in enumerate(zip(result.diagrams, colors)):
        if len(dgm) > 0:
            finite_mask = dgm[:, 1] != np.inf
            if np.any(finite_mask):
                lifetimes = dgm[finite_mask, 1] - dgm[finite_mask, 0]
                ax5.hist(lifetimes, bins=20, alpha=0.5, color=color, 
                        label=f'H{dim} ({len(lifetimes)})', edgecolor='black')
    ax5.set_xlabel('Lifetime (Death - Birth)')
    ax5.set_ylabel('Count')
    ax5.set_title('Feature Lifetime Distribution')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""
    TOPOLOGICAL ANALYSIS SUMMARY
    {'='*45}
    
    Category: {result.category}
    Points analyzed: {result.n_analyzed} / {result.n_samples}
    Method: {result.method}
    
    BETTI NUMBERS (at connection scale):
    {'─'*45}
    β₀ = {result.betti_at_median[0] if len(result.betti_at_median) > 0 else 0}  (connected components)
    β₁ = {result.betti_at_median[1] if len(result.betti_at_median) > 1 else 0}  (loops/cycles)
    β₂ = {result.betti_at_median[2] if len(result.betti_at_median) > 2 else 0}  (voids/cavities)
    
    FEATURE COUNTS:
    {'─'*45}"""
    
    for dim, dgm in enumerate(result.diagrams):
        n_total = len(dgm)
        n_sig = len(result.significant_features.get(dim, []))
        summary_text += f"\n    H{dim}: {n_total} total, {n_sig} significant"
    
    summary_text += f"""
    
    {'='*45}
    INTERPRETATION:
    {result.interpret()}
    """
    
    ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Topological Analysis: {result.category}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 3 analysis."""
    
    # Configuration
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    CATEGORY = "ground_mammal"
    MAX_DIM = 2  # Compute H0, H1, H2
    
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 3: TOPOLOGICAL ANALYSIS")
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
    
    # Run topological analysis
    print("\n" + "=" * 60)
    print("COMPUTING PERSISTENT HOMOLOGY")
    print("=" * 60)
    
    result = analyze_topology(
        data, 
        max_dim=MAX_DIM,
        subsample=50,  # Use all 50 points
        verbose=True
    )
    
    # Print full summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(result.summary())
    
    # Save results
    result_path = f"{RESULTS_DIR}/{CATEGORY}_topology.json"
    with open(result_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"\nSaved results to {result_path}")
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    plot_topological_summary(result, 
                            save_path=f"{RESULTS_DIR}/{CATEGORY}_topology_summary.png")
    
    plot_barcodes(result,
                 save_path=f"{RESULTS_DIR}/{CATEGORY}_barcodes.png")
    
    # Interpretation
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    
    print(f"""
    Topological Analysis of {CATEGORY} embeddings:
    
    {result.interpret()}
    
    What the Betti numbers tell us (at connection scale):
    - β₀ = {result.betti_at_median[0] if result.betti_at_median else '?'}: 
      {'Single connected cluster' if result.betti_at_median and result.betti_at_median[0] == 1 else 'Multiple clusters'}
    
    - β₁ = {result.betti_at_median[1] if len(result.betti_at_median) > 1 else '?'}:
      {'No persistent loops - convex-like structure' if len(result.betti_at_median) > 1 and result.betti_at_median[1] == 0 else 'Has loops - possible circular/toroidal structure'}
    
    - β₂ = {result.betti_at_median[2] if len(result.betti_at_median) > 2 else '?'}:
      {'No voids detected' if len(result.betti_at_median) > 2 and result.betti_at_median[2] == 0 else 'Has voids - possible sphere-like structure'}
    
    Topological signature suggests: 
    {_interpret_topology(result.betti_at_median)}
    
    Next steps (Phase 4):
    - Apply manifold learning algorithms (UMAP, Isomap, etc.)
    - Compare learned manifolds to topological findings
    - Visualize in lower dimensions while preserving structure
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 3 COMPLETE")
    print("=" * 60)
    
    return result


def _interpret_topology(betti: List[int]) -> str:
    """Interpret Betti numbers as geometric shape."""
    if not betti or len(betti) < 2:
        return "Insufficient data for interpretation"
    
    b0, b1 = betti[0], betti[1]
    b2 = betti[2] if len(betti) > 2 else 0
    
    if b0 == 1 and b1 == 0 and b2 == 0:
        return "Contractible/convex-like (topologically trivial)"
    elif b0 == 1 and b1 == 1 and b2 == 0:
        return "Circle-like (S¹) or annulus"
    elif b0 == 1 and b1 == 2 and b2 == 1:
        return "Torus-like (T²)"
    elif b0 == 1 and b1 == 0 and b2 == 1:
        return "Sphere-like (S²)"
    elif b0 == 1 and b1 > 0:
        return f"Has {b1} independent loop(s) - genus {b1//2} surface possible"
    elif b0 > 1:
        return f"Disconnected: {b0} separate components"
    else:
        return "Complex topology - further analysis needed"


if __name__ == "__main__":
    result = main()
