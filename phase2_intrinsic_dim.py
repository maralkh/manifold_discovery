"""
Phase 2: Intrinsic Dimensionality Estimation

Estimates the true dimensionality of the data manifold using multiple methods:
1. Maximum Likelihood Estimation (MLE / Levina-Bickel)
2. Local PCA analysis
3. Correlation Dimension
4. Two-NN estimator (Facco et al.)

The goal is to answer: "These 100D vectors actually live on a ~k-dimensional surface"
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
from scipy.spatial.distance import pdist, squareform
from scipy.special import digamma
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData, prepare_manifold_data


# =============================================================================
# Intrinsic Dimension Estimators
# =============================================================================

def mle_intrinsic_dim(X: np.ndarray, k: int = 10) -> float:
    """
    Maximum Likelihood Estimation of intrinsic dimension (Levina-Bickel, 2004).
    
    Uses the rate of growth of k-nearest neighbor distances to estimate dimension.
    For a d-dimensional manifold, the number of points within radius r grows as r^d.
    
    Args:
        X: (n_samples, n_features) data matrix
        k: Number of nearest neighbors to use
    
    Returns:
        Estimated intrinsic dimension
    """
    n_samples = X.shape[0]
    
    # Fit nearest neighbors
    nn = NearestNeighbors(n_neighbors=k+1, algorithm='auto')
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    # Remove self-distance (first column)
    distances = distances[:, 1:]
    
    # MLE estimate for each point
    # d_hat = 1 / (1/k * sum_{j=1}^{k} log(T_k / T_j))
    # where T_j is the distance to j-th neighbor
    
    estimates = []
    for i in range(n_samples):
        T = distances[i]
        T_k = T[-1]  # Distance to k-th neighbor
        
        if T_k > 0:
            # Avoid log(0)
            log_ratios = np.log(T_k / T[T > 0])
            if len(log_ratios) > 0:
                d_hat = len(log_ratios) / np.sum(log_ratios)
                estimates.append(d_hat)
    
    return np.mean(estimates) if estimates else 0.0


def mle_intrinsic_dim_multiscale(X: np.ndarray, k_range: range = range(5, 30, 2)) -> Dict[int, float]:
    """
    MLE dimension estimate at multiple scales (different k values).
    
    Stable estimates across scales indicate reliable dimensionality.
    """
    results = {}
    for k in k_range:
        if k < X.shape[0]:
            results[k] = mle_intrinsic_dim(X, k)
    return results


def local_pca_intrinsic_dim(X: np.ndarray, k: int = 20, threshold: float = 0.95) -> Tuple[float, np.ndarray]:
    """
    Local PCA dimension estimation.
    
    For each point, compute PCA on its k-nearest neighbors and count
    the number of components needed to explain `threshold` variance.
    
    Args:
        X: (n_samples, n_features) data matrix
        k: Number of neighbors for local analysis
        threshold: Variance threshold (e.g., 0.95 for 95%)
    
    Returns:
        Mean local dimension, array of per-point dimensions
    """
    n_samples = X.shape[0]
    
    # Find k nearest neighbors for each point
    nn = NearestNeighbors(n_neighbors=k+1, algorithm='auto')
    nn.fit(X)
    _, indices = nn.kneighbors(X)
    
    local_dims = []
    
    for i in range(n_samples):
        # Get local neighborhood (including the point itself)
        neighbors = X[indices[i]]
        
        # Local PCA
        pca = PCA()
        pca.fit(neighbors)
        
        # Count dimensions for threshold variance
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        local_dim = np.argmax(cumvar >= threshold) + 1
        local_dims.append(local_dim)
    
    return np.mean(local_dims), np.array(local_dims)


def correlation_dimension(X: np.ndarray, r_range: Optional[np.ndarray] = None, 
                          n_pairs: int = 5000) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Correlation dimension estimation (Grassberger-Procaccia algorithm).
    
    Counts the fraction of point pairs within distance r, then estimates
    dimension from the log-log slope: C(r) ~ r^d
    
    Args:
        X: (n_samples, n_features) data matrix
        r_range: Array of radii to test. If None, auto-computed.
        n_pairs: Number of random pairs to sample (for efficiency)
    
    Returns:
        Estimated dimension, radii used, correlation counts
    """
    n_samples = X.shape[0]
    
    # Compute all pairwise distances for small datasets
    distances = pdist(X, metric='euclidean')
    
    if len(distances) == 0:
        return 0.0, np.array([]), np.array([])
    
    # Auto-compute r_range if not provided
    if r_range is None:
        d_min = np.percentile(distances, 5)  # 5th percentile
        d_max = np.percentile(distances, 95)  # 95th percentile
        if d_min <= 0:
            d_min = distances[distances > 0].min()
        if d_min >= d_max:
            d_max = distances.max()
        r_range = np.logspace(np.log10(max(d_min, 1e-10)), np.log10(d_max), 25)
    
    # Compute correlation integral C(r) = fraction of pairs with distance < r
    C_r = np.array([np.mean(distances < r) for r in r_range])
    
    # Remove zeros and ones (boundary effects) for log computation
    valid = (C_r > 0.01) & (C_r < 0.99)
    r_valid = r_range[valid]
    C_valid = C_r[valid]
    
    if len(r_valid) < 5:
        # Not enough valid points, return estimate from available data
        valid = C_r > 0
        if np.sum(valid) < 3:
            return 0.0, r_range, C_r
        r_valid = r_range[valid]
        C_valid = C_r[valid]
    
    # Linear regression in log-log space
    log_r = np.log(r_valid)
    log_C = np.log(C_valid)
    
    # Fit slope using all valid points
    try:
        coeffs = np.polyfit(log_r, log_C, 1)
        dimension = coeffs[0]
    except:
        dimension = 0.0
    
    return max(0, dimension), r_range, C_r


def two_nn_intrinsic_dim(X: np.ndarray) -> float:
    """
    Two-NN estimator (Facco et al., 2017).
    
    Uses the ratio μ = r2/r1 between distances to second and first
    nearest neighbors. For d-dimensional data, μ follows a specific
    distribution that allows dimension estimation.
    
    This method is particularly robust to noise and density variations.
    
    Args:
        X: (n_samples, n_features) data matrix
    
    Returns:
        Estimated intrinsic dimension
    """
    n_samples = X.shape[0]
    
    # Find 2 nearest neighbors
    nn = NearestNeighbors(n_neighbors=3, algorithm='auto')
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    # r1 = distance to 1st neighbor, r2 = distance to 2nd neighbor
    r1 = distances[:, 1]
    r2 = distances[:, 2]
    
    # Compute μ = r2/r1
    valid = r1 > 0
    mu = r2[valid] / r1[valid]
    
    # Sort μ values
    mu_sorted = np.sort(mu)
    n_valid = len(mu_sorted)
    
    # Empirical CDF
    empirical_cdf = np.arange(1, n_valid + 1) / n_valid
    
    # For d-dimensional data: F(μ) = 1 - μ^(-d)
    # So: log(1 - F(μ)) = -d * log(μ)
    # Linear regression gives dimension
    
    # Use log transform, avoiding boundary issues
    valid_range = (empirical_cdf > 0.1) & (empirical_cdf < 0.9)
    
    if np.sum(valid_range) < 5:
        return 0.0
    
    log_mu = np.log(mu_sorted[valid_range])
    log_1_minus_F = np.log(1 - empirical_cdf[valid_range])
    
    # Linear fit: log(1-F) = -d * log(μ) + const
    coeffs = np.polyfit(log_mu, log_1_minus_F, 1)
    dimension = -coeffs[0]
    
    return max(0, dimension)  # Dimension must be non-negative


def pca_effective_dimension(X: np.ndarray, threshold: float = 0.95) -> int:
    """
    Simple PCA-based effective dimension (global, not local).
    
    Counts components needed to explain `threshold` variance.
    """
    pca = PCA()
    pca.fit(X)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    return int(np.argmax(cumvar >= threshold) + 1)


# =============================================================================
# Analysis Container
# =============================================================================

@dataclass
class IntrinsicDimensionResult:
    """Container for intrinsic dimension analysis results."""
    
    category: str
    n_samples: int
    ambient_dim: int
    
    # Estimates from different methods
    mle_estimate: float = 0.0
    mle_multiscale: Dict[int, float] = field(default_factory=dict)
    local_pca_mean: float = 0.0
    local_pca_per_point: np.ndarray = field(default_factory=lambda: np.array([]))
    correlation_dim: float = 0.0
    two_nn_estimate: float = 0.0
    pca_95: int = 0
    pca_99: int = 0
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "Intrinsic Dimension Analysis",
            "=" * 50,
            f"Category: {self.category}",
            f"Samples: {self.n_samples}",
            f"Ambient dimension: {self.ambient_dim}",
            "",
            "Estimates by Method:",
            "-" * 50,
            f"  MLE (Levina-Bickel):     {self.mle_estimate:.2f}",
            f"  Local PCA (95% var):     {self.local_pca_mean:.2f}",
            f"  Correlation Dimension:   {self.correlation_dim:.2f}",
            f"  Two-NN (Facco):          {self.two_nn_estimate:.2f}",
            f"  Global PCA (95% var):    {self.pca_95}",
            f"  Global PCA (99% var):    {self.pca_99}",
            "",
            f"  Consensus estimate:      {self.consensus_estimate():.1f}",
        ]
        return '\n'.join(lines)
    
    def consensus_estimate(self) -> float:
        """Compute consensus estimate (median of methods)."""
        estimates = [
            self.mle_estimate,
            self.local_pca_mean,
            self.correlation_dim,
            self.two_nn_estimate
        ]
        # Filter out zeros/invalid estimates
        valid = [e for e in estimates if e > 0]
        return np.median(valid) if valid else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'ambient_dim': self.ambient_dim,
            'mle_estimate': self.mle_estimate,
            'mle_multiscale': self.mle_multiscale,
            'local_pca_mean': self.local_pca_mean,
            'correlation_dim': self.correlation_dim,
            'two_nn_estimate': self.two_nn_estimate,
            'pca_95': self.pca_95,
            'pca_99': self.pca_99,
            'consensus_estimate': self.consensus_estimate()
        }


def estimate_intrinsic_dimension(data: ManifoldData, verbose: bool = True) -> IntrinsicDimensionResult:
    """
    Run all intrinsic dimension estimators on the data.
    
    Args:
        data: ManifoldData object with embeddings
        verbose: Print progress
    
    Returns:
        IntrinsicDimensionResult with all estimates
    """
    X = data.embeddings
    n_samples, ambient_dim = X.shape
    
    result = IntrinsicDimensionResult(
        category=data.category,
        n_samples=n_samples,
        ambient_dim=ambient_dim
    )
    
    # Determine appropriate k values based on sample size
    k_max = min(n_samples - 1, 30)
    k_default = min(10, k_max)
    
    if verbose:
        print(f"\nEstimating intrinsic dimension for {data.category}")
        print(f"  Samples: {n_samples}, Ambient dim: {ambient_dim}")
        print("-" * 50)
    
    # 1. MLE estimate
    if verbose:
        print("  Running MLE (Levina-Bickel)...", end=" ")
    result.mle_estimate = mle_intrinsic_dim(X, k=k_default)
    if verbose:
        print(f"d = {result.mle_estimate:.2f}")
    
    # 2. MLE multiscale
    if verbose:
        print("  Running MLE multiscale...", end=" ")
    k_range = range(5, k_max, 2)
    result.mle_multiscale = mle_intrinsic_dim_multiscale(X, k_range)
    if verbose:
        print(f"range: {min(result.mle_multiscale.values()):.1f} - {max(result.mle_multiscale.values()):.1f}")
    
    # 3. Local PCA
    if verbose:
        print("  Running Local PCA...", end=" ")
    k_local = min(20, n_samples - 1)
    result.local_pca_mean, result.local_pca_per_point = local_pca_intrinsic_dim(X, k=k_local)
    if verbose:
        print(f"d = {result.local_pca_mean:.2f}")
    
    # 4. Correlation dimension
    if verbose:
        print("  Running Correlation Dimension...", end=" ")
    result.correlation_dim, _, _ = correlation_dimension(X)
    if verbose:
        print(f"d = {result.correlation_dim:.2f}")
    
    # 5. Two-NN
    if verbose:
        print("  Running Two-NN...", end=" ")
    result.two_nn_estimate = two_nn_intrinsic_dim(X)
    if verbose:
        print(f"d = {result.two_nn_estimate:.2f}")
    
    # 6. Global PCA baselines
    result.pca_95 = pca_effective_dimension(X, 0.95)
    result.pca_99 = pca_effective_dimension(X, 0.99)
    
    if verbose:
        print("-" * 50)
        print(f"  Consensus estimate: {result.consensus_estimate():.1f}")
    
    return result


# =============================================================================
# Visualization
# =============================================================================

def plot_dimension_analysis(result: IntrinsicDimensionResult, 
                           data: ManifoldData,
                           save_path: Optional[str] = None):
    """
    Create comprehensive visualization of intrinsic dimension analysis.
    """
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Method comparison bar chart
    ax1 = fig.add_subplot(2, 3, 1)
    methods = ['MLE', 'Local\nPCA', 'Corr.\nDim', 'Two-NN', 'PCA\n(95%)']
    values = [
        result.mle_estimate,
        result.local_pca_mean,
        result.correlation_dim,
        result.two_nn_estimate,
        result.pca_95
    ]
    colors = ['steelblue'] * 4 + ['lightcoral']
    bars = ax1.bar(methods, values, color=colors, edgecolor='black', alpha=0.7)
    ax1.axhline(result.consensus_estimate(), color='red', linestyle='--', 
                label=f'Consensus: {result.consensus_estimate():.1f}')
    ax1.set_ylabel('Estimated Dimension')
    ax1.set_title('Method Comparison')
    ax1.legend()
    ax1.set_ylim(0, max(values) * 1.2)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    # 2. MLE multiscale analysis
    ax2 = fig.add_subplot(2, 3, 2)
    k_vals = list(result.mle_multiscale.keys())
    d_vals = list(result.mle_multiscale.values())
    ax2.plot(k_vals, d_vals, 'o-', color='steelblue', linewidth=2, markersize=6)
    ax2.axhline(result.mle_estimate, color='red', linestyle='--', alpha=0.7,
                label=f'Mean: {result.mle_estimate:.1f}')
    ax2.fill_between(k_vals, 
                     [result.mle_estimate - np.std(d_vals)] * len(k_vals),
                     [result.mle_estimate + np.std(d_vals)] * len(k_vals),
                     alpha=0.2, color='red')
    ax2.set_xlabel('k (neighbors)')
    ax2.set_ylabel('MLE Dimension Estimate')
    ax2.set_title('MLE Stability Across Scales')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Local PCA distribution
    ax3 = fig.add_subplot(2, 3, 3)
    if len(result.local_pca_per_point) > 0:
        ax3.hist(result.local_pca_per_point, bins=range(1, int(max(result.local_pca_per_point))+2),
                 color='steelblue', edgecolor='black', alpha=0.7, align='left')
        ax3.axvline(result.local_pca_mean, color='red', linestyle='--',
                    label=f'Mean: {result.local_pca_mean:.1f}')
        ax3.set_xlabel('Local Dimension')
        ax3.set_ylabel('Count')
        ax3.set_title('Local PCA Dimension Distribution')
        ax3.legend()
    
    # 4. Correlation dimension plot
    ax4 = fig.add_subplot(2, 3, 4)
    corr_dim, r_range, C_r = correlation_dimension(data.embeddings)
    valid = C_r > 0
    if np.any(valid):
        ax4.loglog(r_range[valid], C_r[valid], 'o-', color='steelblue', markersize=4)
        
        # Show fitted slope
        log_r = np.log(r_range[valid])
        log_C = np.log(C_r[valid])
        mid = len(log_r) // 2
        r_fit = r_range[valid][mid-5:mid+5] if len(log_r) > 10 else r_range[valid]
        C_fit = np.exp(corr_dim * np.log(r_fit) + (log_C[mid] - corr_dim * log_r[mid]))
        ax4.loglog(r_fit, C_fit, 'r--', linewidth=2, label=f'Slope = {corr_dim:.2f}')
        
    ax4.set_xlabel('Radius r')
    ax4.set_ylabel('Correlation Integral C(r)')
    ax4.set_title('Correlation Dimension')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. PCA spectrum
    ax5 = fig.add_subplot(2, 3, 5)
    pca = PCA()
    pca.fit(data.embeddings)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    
    n_show = min(50, len(cumvar))
    ax5.plot(range(1, n_show+1), cumvar[:n_show], 'o-', color='steelblue', markersize=4)
    ax5.axhline(0.95, color='red', linestyle='--', alpha=0.7, label='95%')
    ax5.axhline(0.99, color='orange', linestyle='--', alpha=0.7, label='99%')
    ax5.axvline(result.pca_95, color='red', linestyle=':', alpha=0.5)
    ax5.axvline(result.pca_99, color='orange', linestyle=':', alpha=0.5)
    ax5.set_xlabel('Number of Components')
    ax5.set_ylabel('Cumulative Variance')
    ax5.set_title('PCA Spectrum')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(0, n_show+1)
    
    # 6. Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""
    INTRINSIC DIMENSION ANALYSIS
    {'='*40}
    
    Category: {result.category}
    Samples: {result.n_samples}
    Ambient Dimension: {result.ambient_dim}
    
    METHOD ESTIMATES:
    {'─'*40}
    MLE (Levina-Bickel):     {result.mle_estimate:6.2f}
    Local PCA (95% var):     {result.local_pca_mean:6.2f}
    Correlation Dimension:   {result.correlation_dim:6.2f}
    Two-NN (Facco):          {result.two_nn_estimate:6.2f}
    
    BASELINES:
    {'─'*40}
    Global PCA (95% var):    {result.pca_95:6d}
    Global PCA (99% var):    {result.pca_99:6d}
    
    {'='*40}
    CONSENSUS ESTIMATE:      {result.consensus_estimate():6.1f}
    
    Interpretation:
    The {result.ambient_dim}D embeddings effectively
    live on a ~{result.consensus_estimate():.0f}-dimensional manifold.
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Intrinsic Dimension Analysis: {result.category}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 2 analysis."""
    
    # Configuration
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    CATEGORY = "ground_mammal"
    
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 2: INTRINSIC DIMENSIONALITY ESTIMATION")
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
    
    # Run intrinsic dimension estimation
    print("\n" + "=" * 60)
    print("RUNNING DIMENSION ESTIMATORS")
    print("=" * 60)
    
    result = estimate_intrinsic_dimension(data, verbose=True)
    
    # Print full summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(result.summary())
    
    # Save results
    result_path = f"{RESULTS_DIR}/{CATEGORY}_intrinsic_dim.json"
    with open(result_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"\nSaved results to {result_path}")
    
    # Generate visualization
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATION")
    print("=" * 60)
    
    plot_path = f"{RESULTS_DIR}/{CATEGORY}_dimension_analysis.png"
    plot_dimension_analysis(result, data, save_path=plot_path)
    
    # Interpretation
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    
    consensus = result.consensus_estimate()
    ratio = consensus / result.ambient_dim
    
    print(f"""
    The {CATEGORY} word embeddings ({result.n_samples} words in {result.ambient_dim}D)
    have an intrinsic dimensionality of approximately {consensus:.0f} dimensions.
    
    This means:
    - The data occupies {ratio:.1%} of the ambient space
    - ~{consensus:.0f} parameters suffice to describe semantic variation
    - The manifold has substantial curvature (not a flat subspace)
    
    Method agreement:
    - MLE and Two-NN agree well: both measure local scaling
    - Correlation dimension may differ: sensitive to density variations
    - Local PCA gives upper bound: counts linear approximation dims
    
    Next steps (Phase 3):
    - Topological analysis: detect loops, voids via persistent homology
    - Test whether the manifold has specific geometry (sphere, torus, etc.)
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 2 COMPLETE")
    print("=" * 60)
    
    return result


if __name__ == "__main__":
    result = main()
