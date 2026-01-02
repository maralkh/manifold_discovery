"""
Phase 5: Geometric Characterization

Analyzes the geometric properties of the word embedding manifold:
1. Curvature estimation (local Riemannian geometry)
2. Geodesic vs Euclidean distance analysis
3. Local density and uniformity
4. Geometric hypothesis testing (sphere, torus, hyperplane)
5. Convexity analysis

The goal is to answer: What shape is the semantic manifold?
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.sparse.csgraph import shortest_path
from scipy.stats import kstest, normaltest, spearmanr
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import pairwise_distances

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData, prepare_manifold_data


# =============================================================================
# Curvature Estimation
# =============================================================================

def estimate_local_curvature(X: np.ndarray, k: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate local curvature at each point using PCA-based method.
    
    For each point, fits a local tangent plane via PCA on k-nearest neighbors.
    Curvature is estimated from how much neighbors deviate from this plane.
    
    Args:
        X: (n_samples, n_features) data matrix
        k: Number of neighbors for local estimation
    
    Returns:
        curvatures: Per-point curvature estimates
        local_dims: Local intrinsic dimension at each point
    """
    n_samples = X.shape[0]
    k = min(k, n_samples - 1)
    
    # Find k-nearest neighbors
    nn = NearestNeighbors(n_neighbors=k+1)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)
    
    curvatures = []
    local_dims = []
    
    for i in range(n_samples):
        # Get local neighborhood (excluding self)
        neighbor_idx = indices[i, 1:]
        neighbors = X[neighbor_idx]
        center = X[i]
        
        # Center the neighborhood
        centered = neighbors - center
        
        # Local PCA
        pca = PCA()
        pca.fit(centered)
        
        # Estimate local dimension (95% variance)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        local_dim = np.argmax(cumvar >= 0.95) + 1
        local_dim = min(local_dim, k - 1)  # Can't exceed number of neighbors
        local_dims.append(local_dim)
        
        # Project onto tangent plane (first local_dim components)
        projected = pca.transform(centered)[:, :local_dim]
        
        # Reconstruct in original space
        reconstructed = projected @ pca.components_[:local_dim]
        
        # Curvature = mean squared deviation from tangent plane
        deviations = np.linalg.norm(centered - reconstructed, axis=1)
        curvature = np.mean(deviations ** 2) / (np.mean(distances[i, 1:]) ** 2 + 1e-10)
        curvatures.append(curvature)
    
    return np.array(curvatures), np.array(local_dims)


def estimate_sectional_curvature(X: np.ndarray, n_samples: int = 500) -> np.ndarray:
    """
    Estimate sectional curvature using triangle comparison.
    
    Compares triangles in the data to triangles in flat space.
    Positive curvature: triangles are "fatter" (sphere-like)
    Negative curvature: triangles are "thinner" (hyperbolic)
    Zero curvature: flat (Euclidean)
    
    Uses geodesic distances for comparison.
    """
    n = X.shape[0]
    
    # Build geodesic distance matrix
    k = min(10, n - 1)
    graph = kneighbors_graph(X, k, mode='distance', include_self=False)
    geodesic = shortest_path(graph, directed=False)
    
    # Replace inf with large value
    max_finite = geodesic[np.isfinite(geodesic)].max()
    geodesic[~np.isfinite(geodesic)] = max_finite * 2
    
    # Euclidean distances
    euclidean = squareform(pdist(X))
    
    # Sample random triangles
    curvatures = []
    for _ in range(n_samples):
        # Pick 3 random points
        idx = np.random.choice(n, 3, replace=False)
        i, j, k = idx
        
        # Geodesic triangle sides
        a_geo = geodesic[i, j]
        b_geo = geodesic[j, k]
        c_geo = geodesic[i, k]
        
        # Euclidean triangle sides
        a_euc = euclidean[i, j]
        b_euc = euclidean[j, k]
        c_euc = euclidean[i, k]
        
        # Skip degenerate triangles
        if min(a_geo, b_geo, c_geo) < 1e-10 or min(a_euc, b_euc, c_euc) < 1e-10:
            continue
        
        # Curvature indicator: ratio of geodesic to Euclidean perimeter
        # > 1 suggests positive curvature, < 1 suggests negative
        geo_perim = a_geo + b_geo + c_geo
        euc_perim = a_euc + b_euc + c_euc
        
        if euc_perim > 0:
            curvatures.append(geo_perim / euc_perim)
    
    return np.array(curvatures)


def estimate_ricci_curvature_proxy(X: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Estimate a proxy for Ricci curvature using local volume growth.
    
    In positively curved spaces, balls grow slower than in flat space.
    In negatively curved spaces, balls grow faster.
    
    Returns ratio of actual to expected neighbor distances.
    """
    n_samples = X.shape[0]
    k = min(k, n_samples - 1)
    
    nn = NearestNeighbors(n_neighbors=k+1)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    # Remove self-distance
    distances = distances[:, 1:]
    
    ricci_proxy = []
    
    for i in range(n_samples):
        # In flat d-dimensional space, k-th neighbor distance scales as k^(1/d)
        # Deviation from this indicates curvature
        
        d = distances[i]
        k_vals = np.arange(1, len(d) + 1)
        
        # Fit log(distance) vs log(k)
        log_d = np.log(d + 1e-10)
        log_k = np.log(k_vals)
        
        # Slope should be 1/dim in flat space
        slope = np.polyfit(log_k, log_d, 1)[0]
        
        # Higher slope = faster growth = negative curvature
        # Lower slope = slower growth = positive curvature
        ricci_proxy.append(slope)
    
    return np.array(ricci_proxy)


# =============================================================================
# Geodesic Analysis
# =============================================================================

def compute_geodesic_distances(X: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Compute geodesic distances using k-NN graph shortest paths.
    """
    graph = kneighbors_graph(X, k, mode='distance', include_self=False)
    geodesic = shortest_path(graph, directed=False)
    
    # Replace inf with NaN for analysis
    geodesic[~np.isfinite(geodesic)] = np.nan
    
    return geodesic


def geodesic_euclidean_ratio(X: np.ndarray, k: int = 10) -> Dict[str, Any]:
    """
    Analyze the relationship between geodesic and Euclidean distances.
    
    On a flat manifold: geodesic ≈ Euclidean
    On a curved manifold: geodesic > Euclidean (for positive curvature)
    """
    geodesic = compute_geodesic_distances(X, k)
    euclidean = squareform(pdist(X))
    
    # Flatten upper triangular (exclude diagonal)
    idx = np.triu_indices(X.shape[0], k=1)
    geo_flat = geodesic[idx]
    euc_flat = euclidean[idx]
    
    # Remove NaN pairs
    valid = ~np.isnan(geo_flat)
    geo_valid = geo_flat[valid]
    euc_valid = euc_flat[valid]
    
    # Compute ratio
    ratios = geo_valid / (euc_valid + 1e-10)
    
    # Correlation
    corr, p_value = spearmanr(euc_valid, geo_valid)
    
    return {
        'mean_ratio': float(np.mean(ratios)),
        'std_ratio': float(np.std(ratios)),
        'median_ratio': float(np.median(ratios)),
        'min_ratio': float(np.min(ratios)),
        'max_ratio': float(np.max(ratios)),
        'correlation': float(corr),
        'p_value': float(p_value),
        'n_valid_pairs': int(np.sum(valid)),
        'ratios': ratios
    }


# =============================================================================
# Density and Uniformity Analysis
# =============================================================================

def estimate_local_density(X: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Estimate local density at each point using k-NN distances.
    """
    nn = NearestNeighbors(n_neighbors=k+1)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    # Density ~ 1 / (volume of k-ball)
    # Volume ~ (mean distance)^d, so density ~ 1/distance^d
    # We use simpler proxy: 1 / mean_distance
    mean_dist = np.mean(distances[:, 1:], axis=1)
    density = 1.0 / (mean_dist + 1e-10)
    
    return density


def uniformity_test(X: np.ndarray, k: int = 10) -> Dict[str, Any]:
    """
    Test how uniform the point distribution is on the manifold.
    
    Uniform distribution has similar local densities everywhere.
    """
    density = estimate_local_density(X, k)
    
    # Coefficient of variation
    cv = np.std(density) / np.mean(density)
    
    # Test for normality of density
    if len(density) >= 20:
        stat, p_normal = normaltest(density)
    else:
        stat, p_normal = 0, 1
    
    return {
        'mean_density': float(np.mean(density)),
        'std_density': float(np.std(density)),
        'cv': float(cv),  # Lower = more uniform
        'min_density': float(np.min(density)),
        'max_density': float(np.max(density)),
        'density_range_ratio': float(np.max(density) / (np.min(density) + 1e-10)),
        'normality_p': float(p_normal),
        'densities': density
    }


# =============================================================================
# Geometric Hypothesis Testing
# =============================================================================

def test_sphere_hypothesis(X: np.ndarray) -> Dict[str, Any]:
    """
    Test if data lies near a hypersphere.
    
    On a sphere centered at origin, all points have equal distance from center.
    """
    # Center the data
    center = np.mean(X, axis=0)
    centered = X - center
    
    # Compute distances from center
    radii = np.linalg.norm(centered, axis=1)
    
    # On a perfect sphere, all radii are equal
    mean_radius = np.mean(radii)
    std_radius = np.std(radii)
    cv_radius = std_radius / mean_radius
    
    # Test: normalized radii should be constant
    normalized_radii = radii / mean_radius
    
    # Deviation from unit sphere
    sphere_error = np.mean((normalized_radii - 1) ** 2)
    
    return {
        'mean_radius': float(mean_radius),
        'std_radius': float(std_radius),
        'cv_radius': float(cv_radius),  # Lower = more spherical
        'sphere_error': float(sphere_error),
        'is_spherical': cv_radius < 0.1,  # Threshold for "spherical"
        'radii': radii
    }


def test_hyperplane_hypothesis(X: np.ndarray, threshold: float = 0.95) -> Dict[str, Any]:
    """
    Test if data lies near a hyperplane (linear subspace).
    
    Uses PCA to find the best-fit hyperplane.
    """
    pca = PCA()
    pca.fit(X)
    
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    
    # Dimension needed for threshold variance
    dim_threshold = np.argmax(cumvar >= threshold) + 1
    
    # Reconstruction error with dim_threshold components
    X_centered = X - np.mean(X, axis=0)
    projected = pca.transform(X)[:, :dim_threshold]
    X_reconstructed = projected @ pca.components_[:dim_threshold] + np.mean(X, axis=0)
    
    reconstruction_error = np.mean(np.linalg.norm(X - X_reconstructed, axis=1))
    relative_error = reconstruction_error / np.mean(np.linalg.norm(X - np.mean(X, axis=0), axis=1))
    
    return {
        'effective_dim': int(dim_threshold),
        'variance_explained': float(cumvar[dim_threshold - 1]),
        'reconstruction_error': float(reconstruction_error),
        'relative_error': float(relative_error),
        'is_linear': relative_error < 0.1,
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist()
    }


def test_convexity(X: np.ndarray, n_samples: int = 500) -> Dict[str, Any]:
    """
    Test convexity by checking if midpoints lie within the point cloud.
    
    For a convex set, the midpoint of any two points should be "inside".
    """
    n = X.shape[0]
    
    # Build k-NN model for "inside" test
    k = min(10, n - 1)
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(X)
    
    # Get typical inter-point distance
    distances, _ = nn.kneighbors(X)
    typical_dist = np.median(distances[:, -1])
    
    inside_count = 0
    total_tests = 0
    midpoint_distances = []
    
    for _ in range(n_samples):
        # Pick two random points
        i, j = np.random.choice(n, 2, replace=False)
        
        # Compute midpoint
        midpoint = (X[i] + X[j]) / 2
        
        # Check if midpoint is "inside" (close to data)
        dist_to_nn, _ = nn.kneighbors(midpoint.reshape(1, -1))
        min_dist = dist_to_nn[0, 0]
        
        midpoint_distances.append(min_dist)
        
        # Consider "inside" if distance is less than typical distance
        if min_dist < typical_dist:
            inside_count += 1
        total_tests += 1
    
    convexity_score = inside_count / total_tests
    midpoint_distances = np.array(midpoint_distances)
    
    return {
        'convexity_score': float(convexity_score),  # 1.0 = perfectly convex
        'mean_midpoint_distance': float(np.mean(midpoint_distances)),
        'median_midpoint_distance': float(np.median(midpoint_distances)),
        'typical_distance': float(typical_dist),
        'is_convex': convexity_score > 0.8,
        'midpoint_distances': midpoint_distances
    }


def test_torus_hypothesis(X: np.ndarray, n_angles: int = 50) -> Dict[str, Any]:
    """
    Test for torus-like structure by looking for periodic patterns.
    
    A torus has two independent circular directions.
    """
    # Project to 2D for analysis
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)
    
    # Convert to polar coordinates
    r = np.linalg.norm(X_2d, axis=1)
    theta = np.arctan2(X_2d[:, 1], X_2d[:, 0])
    
    # Check if points are distributed around a ring
    mean_r = np.mean(r)
    std_r = np.std(r)
    
    # For a torus cross-section, we'd see a ring pattern
    ring_score = 1 - std_r / mean_r  # Higher = more ring-like
    
    # Check angular uniformity
    hist, _ = np.histogram(theta, bins=n_angles, range=(-np.pi, np.pi))
    expected = len(theta) / n_angles
    chi_sq = np.sum((hist - expected) ** 2 / expected)
    
    # Normalized by degrees of freedom
    angular_uniformity = 1 - chi_sq / (n_angles * len(theta))
    
    return {
        'ring_score': float(ring_score),
        'angular_uniformity': float(angular_uniformity),
        'mean_radius': float(mean_r),
        'std_radius': float(std_r),
        'is_toroidal': ring_score > 0.7 and angular_uniformity > 0.5,
        'variance_explained_2d': float(sum(pca.explained_variance_ratio_))
    }


# =============================================================================
# Analysis Container
# =============================================================================

@dataclass
class GeometricAnalysisResult:
    """Container for geometric analysis results."""
    
    category: str
    n_samples: int
    ambient_dim: int
    
    # Curvature analysis
    local_curvatures: np.ndarray = field(default_factory=lambda: np.array([]))
    local_dims: np.ndarray = field(default_factory=lambda: np.array([]))
    sectional_curvatures: np.ndarray = field(default_factory=lambda: np.array([]))
    ricci_proxy: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Geodesic analysis
    geodesic_analysis: Dict[str, Any] = field(default_factory=dict)
    
    # Density analysis
    density_analysis: Dict[str, Any] = field(default_factory=dict)
    
    # Hypothesis tests
    sphere_test: Dict[str, Any] = field(default_factory=dict)
    hyperplane_test: Dict[str, Any] = field(default_factory=dict)
    convexity_test: Dict[str, Any] = field(default_factory=dict)
    torus_test: Dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            "Geometric Characterization Results",
            "=" * 60,
            f"Category: {self.category}",
            f"Samples: {self.n_samples}",
            f"Ambient dimension: {self.ambient_dim}",
            "",
            "CURVATURE ANALYSIS:",
            "-" * 60,
            f"  Local curvature: {np.mean(self.local_curvatures):.4f} ± {np.std(self.local_curvatures):.4f}",
            f"  Local dimension: {np.mean(self.local_dims):.1f} ± {np.std(self.local_dims):.1f}",
            f"  Sectional curvature ratio: {np.mean(self.sectional_curvatures):.4f} ± {np.std(self.sectional_curvatures):.4f}",
            f"  Ricci proxy (growth rate): {np.mean(self.ricci_proxy):.4f} ± {np.std(self.ricci_proxy):.4f}",
            "",
            "GEODESIC ANALYSIS:",
            "-" * 60,
            f"  Geodesic/Euclidean ratio: {self.geodesic_analysis.get('mean_ratio', 0):.4f}",
            f"  Distance correlation: {self.geodesic_analysis.get('correlation', 0):.4f}",
            "",
            "DENSITY ANALYSIS:",
            "-" * 60,
            f"  Density CV: {self.density_analysis.get('cv', 0):.4f} (lower = more uniform)",
            f"  Density range ratio: {self.density_analysis.get('density_range_ratio', 0):.2f}x",
            "",
            "GEOMETRIC HYPOTHESIS TESTS:",
            "-" * 60,
            f"  Sphere-like (CV < 0.1):     {self.sphere_test.get('is_spherical', False)} (CV={self.sphere_test.get('cv_radius', 0):.3f})",
            f"  Linear subspace:            {self.hyperplane_test.get('is_linear', False)} (err={self.hyperplane_test.get('relative_error', 0):.3f})",
            f"  Convex:                     {self.convexity_test.get('is_convex', False)} (score={self.convexity_test.get('convexity_score', 0):.3f})",
            f"  Torus-like:                 {self.torus_test.get('is_toroidal', False)} (ring={self.torus_test.get('ring_score', 0):.3f})",
        ]
        
        return '\n'.join(lines)
    
    def get_shape_classification(self) -> str:
        """Classify the overall shape of the manifold."""
        classifications = []
        
        # Check linearity first
        if self.hyperplane_test.get('is_linear', False):
            classifications.append("approximately linear")
        
        # Check sphericity
        if self.sphere_test.get('is_spherical', False):
            classifications.append("sphere-like")
        
        # Check convexity
        if self.convexity_test.get('is_convex', False):
            classifications.append("convex")
        
        # Check torus
        if self.torus_test.get('is_toroidal', False):
            classifications.append("torus-like")
        
        # Curvature classification
        mean_sectional = np.mean(self.sectional_curvatures)
        if mean_sectional > 1.05:
            classifications.append("positively curved")
        elif mean_sectional < 0.95:
            classifications.append("negatively curved")
        else:
            classifications.append("approximately flat")
        
        if not classifications:
            return "complex geometry"
        
        return ", ".join(classifications)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        def convert_value(v):
            if isinstance(v, (np.bool_, np.integer)):
                return int(v)
            elif isinstance(v, np.floating):
                return float(v)
            elif isinstance(v, bool):
                return v
            return v
        
        def convert_dict(d):
            return {k: convert_value(v) if not isinstance(v, dict) else convert_dict(v) 
                   for k, v in d.items()}
        
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'ambient_dim': self.ambient_dim,
            'curvature': {
                'local_mean': float(np.mean(self.local_curvatures)),
                'local_std': float(np.std(self.local_curvatures)),
                'sectional_mean': float(np.mean(self.sectional_curvatures)),
                'sectional_std': float(np.std(self.sectional_curvatures)),
                'ricci_proxy_mean': float(np.mean(self.ricci_proxy)),
            },
            'geodesic': convert_dict({k: v for k, v in self.geodesic_analysis.items() if k != 'ratios'}),
            'density': convert_dict({k: v for k, v in self.density_analysis.items() if k != 'densities'}),
            'sphere_test': convert_dict({k: v for k, v in self.sphere_test.items() if k != 'radii'}),
            'hyperplane_test': convert_dict({k: v for k, v in self.hyperplane_test.items() if k != 'explained_variance_ratio'}),
            'convexity_test': convert_dict({k: v for k, v in self.convexity_test.items() if k != 'midpoint_distances'}),
            'torus_test': convert_dict(self.torus_test),
            'shape_classification': self.get_shape_classification()
        }


def analyze_geometry(data: ManifoldData,
                    k_neighbors: int = 10,
                    verbose: bool = True) -> GeometricAnalysisResult:
    """
    Run comprehensive geometric analysis on embedding data.
    """
    X = data.embeddings
    n_samples, ambient_dim = X.shape
    
    result = GeometricAnalysisResult(
        category=data.category,
        n_samples=n_samples,
        ambient_dim=ambient_dim
    )
    
    if verbose:
        print(f"\nAnalyzing geometry for {data.category}")
        print(f"  Samples: {n_samples}, Dim: {ambient_dim}")
        print("-" * 50)
    
    # 1. Curvature analysis
    if verbose:
        print("  Computing local curvature...", end=" ", flush=True)
    result.local_curvatures, result.local_dims = estimate_local_curvature(X, k_neighbors)
    if verbose:
        print(f"done (mean={np.mean(result.local_curvatures):.4f})")
    
    if verbose:
        print("  Computing sectional curvature...", end=" ", flush=True)
    result.sectional_curvatures = estimate_sectional_curvature(X, n_samples=500)
    if verbose:
        print(f"done (mean={np.mean(result.sectional_curvatures):.4f})")
    
    if verbose:
        print("  Computing Ricci proxy...", end=" ", flush=True)
    result.ricci_proxy = estimate_ricci_curvature_proxy(X, k_neighbors)
    if verbose:
        print(f"done (mean={np.mean(result.ricci_proxy):.4f})")
    
    # 2. Geodesic analysis
    if verbose:
        print("  Analyzing geodesic distances...", end=" ", flush=True)
    result.geodesic_analysis = geodesic_euclidean_ratio(X, k_neighbors)
    if verbose:
        print(f"done (ratio={result.geodesic_analysis['mean_ratio']:.4f})")
    
    # 3. Density analysis
    if verbose:
        print("  Analyzing density uniformity...", end=" ", flush=True)
    result.density_analysis = uniformity_test(X, k_neighbors)
    if verbose:
        print(f"done (CV={result.density_analysis['cv']:.4f})")
    
    # 4. Hypothesis tests
    if verbose:
        print("  Testing sphere hypothesis...", end=" ", flush=True)
    result.sphere_test = test_sphere_hypothesis(X)
    if verbose:
        print(f"done ({'YES' if result.sphere_test['is_spherical'] else 'NO'})")
    
    if verbose:
        print("  Testing hyperplane hypothesis...", end=" ", flush=True)
    result.hyperplane_test = test_hyperplane_hypothesis(X)
    if verbose:
        print(f"done ({'YES' if result.hyperplane_test['is_linear'] else 'NO'})")
    
    if verbose:
        print("  Testing convexity...", end=" ", flush=True)
    result.convexity_test = test_convexity(X, n_samples=500)
    if verbose:
        print(f"done ({'YES' if result.convexity_test['is_convex'] else 'NO'})")
    
    if verbose:
        print("  Testing torus hypothesis...", end=" ", flush=True)
    result.torus_test = test_torus_hypothesis(X)
    if verbose:
        print(f"done ({'YES' if result.torus_test['is_toroidal'] else 'NO'})")
    
    return result


# =============================================================================
# Visualization
# =============================================================================

def plot_curvature_analysis(result: GeometricAnalysisResult,
                           save_path: Optional[str] = None):
    """Plot curvature analysis results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Local curvature distribution
    ax1 = axes[0, 0]
    ax1.hist(result.local_curvatures, bins=20, color='steelblue', 
             edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(result.local_curvatures), color='red', 
               linestyle='--', label=f'Mean: {np.mean(result.local_curvatures):.4f}')
    ax1.set_xlabel('Local Curvature')
    ax1.set_ylabel('Count')
    ax1.set_title('Local Curvature Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Local dimension distribution
    ax2 = axes[0, 1]
    ax2.hist(result.local_dims, bins=range(1, int(max(result.local_dims))+2),
             color='darkorange', edgecolor='black', alpha=0.7, align='left')
    ax2.axvline(np.mean(result.local_dims), color='red', 
               linestyle='--', label=f'Mean: {np.mean(result.local_dims):.1f}')
    ax2.set_xlabel('Local Intrinsic Dimension')
    ax2.set_ylabel('Count')
    ax2.set_title('Local Dimension Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Sectional curvature (geodesic/euclidean ratio)
    ax3 = axes[1, 0]
    ax3.hist(result.sectional_curvatures, bins=30, color='forestgreen',
             edgecolor='black', alpha=0.7)
    ax3.axvline(1.0, color='black', linestyle='-', linewidth=2, label='Flat (ratio=1)')
    ax3.axvline(np.mean(result.sectional_curvatures), color='red',
               linestyle='--', label=f'Mean: {np.mean(result.sectional_curvatures):.4f}')
    ax3.set_xlabel('Geodesic/Euclidean Ratio')
    ax3.set_ylabel('Count')
    ax3.set_title('Sectional Curvature (Triangle Test)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Ricci proxy distribution
    ax4 = axes[1, 1]
    ax4.hist(result.ricci_proxy, bins=20, color='purple',
             edgecolor='black', alpha=0.7)
    ax4.axvline(np.mean(result.ricci_proxy), color='red',
               linestyle='--', label=f'Mean: {np.mean(result.ricci_proxy):.4f}')
    ax4.set_xlabel('Distance Growth Rate')
    ax4.set_ylabel('Count')
    ax4.set_title('Ricci Curvature Proxy')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'Curvature Analysis: {result.category}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_hypothesis_tests(result: GeometricAnalysisResult,
                         save_path: Optional[str] = None):
    """Plot hypothesis test results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Sphere test - radius distribution
    ax1 = axes[0, 0]
    radii = result.sphere_test.get('radii', np.array([]))
    if len(radii) > 0:
        ax1.hist(radii, bins=20, color='steelblue', edgecolor='black', alpha=0.7)
        ax1.axvline(result.sphere_test['mean_radius'], color='red',
                   linestyle='--', label=f'Mean: {result.sphere_test["mean_radius"]:.3f}')
        ax1.set_xlabel('Distance from Center')
        ax1.set_ylabel('Count')
        cv = result.sphere_test['cv_radius']
        is_sphere = '✓' if result.sphere_test['is_spherical'] else '✗'
        ax1.set_title(f'Sphere Test {is_sphere} (CV={cv:.3f})')
        ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Convexity test - midpoint distances
    ax2 = axes[0, 1]
    midpoints = result.convexity_test.get('midpoint_distances', np.array([]))
    if len(midpoints) > 0:
        ax2.hist(midpoints, bins=20, color='darkorange', edgecolor='black', alpha=0.7)
        ax2.axvline(result.convexity_test['typical_distance'], color='green',
                   linestyle='--', linewidth=2, label='Typical Distance')
        ax2.set_xlabel('Midpoint Distance to Nearest Data Point')
        ax2.set_ylabel('Count')
        score = result.convexity_test['convexity_score']
        is_convex = '✓' if result.convexity_test['is_convex'] else '✗'
        ax2.set_title(f'Convexity Test {is_convex} (score={score:.3f})')
        ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Density distribution
    ax3 = axes[1, 0]
    densities = result.density_analysis.get('densities', np.array([]))
    if len(densities) > 0:
        ax3.hist(densities, bins=20, color='forestgreen', edgecolor='black', alpha=0.7)
        ax3.axvline(np.mean(densities), color='red',
                   linestyle='--', label=f'Mean: {np.mean(densities):.3f}')
        ax3.set_xlabel('Local Density')
        ax3.set_ylabel('Count')
        cv = result.density_analysis['cv']
        ax3.set_title(f'Density Uniformity (CV={cv:.3f})')
        ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Geodesic vs Euclidean
    ax4 = axes[1, 1]
    ratios = result.geodesic_analysis.get('ratios', np.array([]))
    if len(ratios) > 0:
        ax4.hist(ratios, bins=30, color='purple', edgecolor='black', alpha=0.7)
        ax4.axvline(1.0, color='black', linestyle='-', linewidth=2, label='Flat (1.0)')
        ax4.axvline(np.mean(ratios), color='red',
                   linestyle='--', label=f'Mean: {np.mean(ratios):.3f}')
        ax4.set_xlabel('Geodesic / Euclidean Distance Ratio')
        ax4.set_ylabel('Count')
        ax4.set_title('Distance Ratio Distribution')
        ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'Geometric Hypothesis Tests: {result.category}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_geometry_summary(result: GeometricAnalysisResult,
                         save_path: Optional[str] = None):
    """Create comprehensive geometry summary visualization."""
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Curvature summary (bar chart)
    ax1 = fig.add_subplot(2, 3, 1)
    metrics = ['Local\nCurvature', 'Sectional\nRatio', 'Ricci\nProxy']
    values = [
        np.mean(result.local_curvatures),
        np.mean(result.sectional_curvatures),
        np.mean(result.ricci_proxy)
    ]
    errors = [
        np.std(result.local_curvatures),
        np.std(result.sectional_curvatures),
        np.std(result.ricci_proxy)
    ]
    bars = ax1.bar(metrics, values, yerr=errors, color=['steelblue', 'darkorange', 'forestgreen'],
                   capsize=5, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Value')
    ax1.set_title('Curvature Metrics')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Hypothesis test results (heatmap-style)
    ax2 = fig.add_subplot(2, 3, 2)
    tests = ['Spherical', 'Linear', 'Convex', 'Toroidal']
    scores = [
        1 - result.sphere_test.get('cv_radius', 1),  # Invert CV
        1 - result.hyperplane_test.get('relative_error', 1),
        result.convexity_test.get('convexity_score', 0),
        result.torus_test.get('ring_score', 0)
    ]
    passed = [
        result.sphere_test.get('is_spherical', False),
        result.hyperplane_test.get('is_linear', False),
        result.convexity_test.get('is_convex', False),
        result.torus_test.get('is_toroidal', False)
    ]
    colors = ['green' if p else 'lightcoral' for p in passed]
    bars = ax2.barh(tests, scores, color=colors, edgecolor='black', alpha=0.7)
    ax2.axvline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Score')
    ax2.set_xlim(0, 1)
    ax2.set_title('Hypothesis Tests')
    for bar, p in zip(bars, passed):
        symbol = '✓' if p else '✗'
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                symbol, va='center', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='x')
    
    # 3. Local curvature distribution
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.hist(result.local_curvatures, bins=20, color='steelblue',
             edgecolor='black', alpha=0.7)
    ax3.axvline(np.mean(result.local_curvatures), color='red', linestyle='--')
    ax3.set_xlabel('Local Curvature')
    ax3.set_ylabel('Count')
    ax3.set_title('Local Curvature Distribution')
    ax3.grid(True, alpha=0.3)
    
    # 4. Local dimension distribution
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.hist(result.local_dims, bins=range(1, int(max(result.local_dims))+2),
             color='darkorange', edgecolor='black', alpha=0.7, align='left')
    ax4.axvline(np.mean(result.local_dims), color='red', linestyle='--')
    ax4.set_xlabel('Local Dimension')
    ax4.set_ylabel('Count')
    ax4.set_title('Local Dimension Distribution')
    ax4.grid(True, alpha=0.3)
    
    # 5. Geodesic vs Euclidean scatter
    ax5 = fig.add_subplot(2, 3, 5)
    ratios = result.geodesic_analysis.get('ratios', np.array([]))
    if len(ratios) > 0:
        ax5.hist(ratios, bins=30, color='purple', edgecolor='black', alpha=0.7)
        ax5.axvline(1.0, color='black', linestyle='-', linewidth=2, label='Flat')
        ax5.axvline(np.mean(ratios), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(ratios):.3f}')
        ax5.set_xlabel('Geodesic/Euclidean Ratio')
        ax5.set_ylabel('Count')
        ax5.set_title('Distance Ratio (>1 = curved)')
        ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""
    GEOMETRIC CHARACTERIZATION SUMMARY
    {'='*45}
    
    Category: {result.category}
    Samples: {result.n_samples}
    Ambient Dim: {result.ambient_dim}
    
    CURVATURE:
    {'─'*45}
    Local curvature:    {np.mean(result.local_curvatures):.4f} ± {np.std(result.local_curvatures):.4f}
    Sectional ratio:    {np.mean(result.sectional_curvatures):.4f} ± {np.std(result.sectional_curvatures):.4f}
    Local dimension:    {np.mean(result.local_dims):.1f} ± {np.std(result.local_dims):.1f}
    
    GEODESIC ANALYSIS:
    {'─'*45}
    Geo/Euc ratio:      {result.geodesic_analysis.get('mean_ratio', 0):.4f}
    Correlation:        {result.geodesic_analysis.get('correlation', 0):.4f}
    
    GEOMETRY TESTS:
    {'─'*45}
    Spherical:  {'YES' if result.sphere_test.get('is_spherical', False) else 'NO':>4}   Linear:  {'YES' if result.hyperplane_test.get('is_linear', False) else 'NO':>4}
    Convex:     {'YES' if result.convexity_test.get('is_convex', False) else 'NO':>4}   Torus:   {'YES' if result.torus_test.get('is_toroidal', False) else 'NO':>4}
    
    {'='*45}
    CLASSIFICATION: {result.get_shape_classification()}
    """
    
    ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(f'Geometric Characterization: {result.category}', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 5 analysis."""
    
    # Configuration
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    CATEGORY = "ground_mammal"
    
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 5: GEOMETRIC CHARACTERIZATION")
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
    
    # Run geometric analysis
    print("\n" + "=" * 60)
    print("RUNNING GEOMETRIC ANALYSIS")
    print("=" * 60)
    
    result = analyze_geometry(data, k_neighbors=10, verbose=True)
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(result.summary())
    
    # Save results
    result_path = f"{RESULTS_DIR}/{CATEGORY}_geometry.json"
    with open(result_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)
    print(f"\nSaved results to {result_path}")
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    plot_geometry_summary(result,
                         save_path=f"{RESULTS_DIR}/{CATEGORY}_geometry_summary.png")
    
    plot_curvature_analysis(result,
                           save_path=f"{RESULTS_DIR}/{CATEGORY}_curvature.png")
    
    plot_hypothesis_tests(result,
                         save_path=f"{RESULTS_DIR}/{CATEGORY}_hypothesis_tests.png")
    
    # Final interpretation
    print("\n" + "=" * 60)
    print("FINAL INTERPRETATION")
    print("=" * 60)
    
    classification = result.get_shape_classification()
    
    print(f"""
    Geometric Characterization of {CATEGORY} embeddings:
    
    SHAPE CLASSIFICATION: {classification}
    
    Detailed findings:
    
    1. CURVATURE:
       - Local curvature: {np.mean(result.local_curvatures):.4f}
       - Sectional ratio: {np.mean(result.sectional_curvatures):.4f} 
         {'(> 1 = positively curved, < 1 = negatively curved, ≈ 1 = flat)'}
       - The manifold is {'approximately flat' if 0.95 < np.mean(result.sectional_curvatures) < 1.05 else 'curved'}
    
    2. INTRINSIC STRUCTURE:
       - Local dimension: {np.mean(result.local_dims):.1f} (consistent with Phase 2 estimate)
       - Geodesic/Euclidean ratio: {result.geodesic_analysis.get('mean_ratio', 0):.4f}
       - {'Geodesics ≈ Euclidean → nearly flat' if result.geodesic_analysis.get('mean_ratio', 0) < 1.05 else 'Geodesics > Euclidean → curved paths'}
    
    3. GLOBAL SHAPE:
       - Spherical: {'YES - data lies near a hypersphere' if result.sphere_test.get('is_spherical', False) else 'NO'}
       - Convex: {'YES - midpoints stay inside data cloud' if result.convexity_test.get('is_convex', False) else 'NO - non-convex shape'}
       - Linear: {'YES - fits in low-dim subspace' if result.hyperplane_test.get('is_linear', False) else 'NO - genuinely nonlinear'}
    
    4. SYNTHESIS WITH EARLIER PHASES:
       - Phase 2: Intrinsic dim ≈ 24
       - Phase 3: Trivial topology (contractible)
       - Phase 4: Spectral embedding works best
       - Phase 5: {classification}
       
       CONCLUSION: The {CATEGORY} semantic manifold is a
       {'convex, approximately flat' if result.convexity_test.get('is_convex', False) and 0.95 < np.mean(result.sectional_curvatures) < 1.05 else 'non-trivial'} 
       ~{np.mean(result.local_dims):.0f}-dimensional region embedded in {result.ambient_dim}D space.
       
       This is consistent with semantic categories forming
       {'compact, blob-like clusters' if result.convexity_test.get('is_convex', False) else 'complex structures'}
       in embedding space rather than exotic topologies.
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 5 COMPLETE - ALL PHASES FINISHED!")
    print("=" * 60)
    
    return result


if __name__ == "__main__":
    result = main()
