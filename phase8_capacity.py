"""
Phase 8: Manifold Encoding Capacity

Measures how much information each category manifold can encode:
1. Volume-based capacity (geometric)
2. Metric entropy (ε-covering/packing numbers)
3. Rate-distortion analysis (bits vs. accuracy)
4. Effective dimension (statistical complexity)
5. Quantization capacity (discrete encoding)

The goal is to answer: How many distinct concepts can each manifold represent?
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.spatial import ConvexHull
from scipy.special import gamma
from scipy.stats import entropy as scipy_entropy
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import warnings

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData


# =============================================================================
# Volume Estimation
# =============================================================================

def estimate_volume_convex_hull(X: np.ndarray) -> Dict[str, float]:
    """
    Estimate manifold volume using convex hull.
    Only works well for low intrinsic dimension.
    """
    n_samples, n_dims = X.shape
    
    # Project to intrinsic dimension for hull computation
    n_components = min(n_samples - 1, n_dims, 10)
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)
    
    # Compute convex hull in reduced space
    try:
        if n_components >= 2:
            hull = ConvexHull(X_reduced[:, :min(n_components, n_samples-1)])
            volume = hull.volume
            surface_area = hull.area
        else:
            # 1D case
            volume = np.max(X_reduced) - np.min(X_reduced)
            surface_area = 2.0
    except Exception as e:
        # Hull computation failed
        volume = 0.0
        surface_area = 0.0
    
    # Variance explained
    var_explained = np.sum(pca.explained_variance_ratio_)
    
    return {
        'convex_hull_volume': float(volume),
        'surface_area': float(surface_area),
        'hull_dimension': n_components,
        'variance_explained': float(var_explained)
    }


def estimate_volume_ball_packing(X: np.ndarray, 
                                 radius: float = None) -> Dict[str, float]:
    """
    Estimate volume by counting non-overlapping balls that fit.
    """
    n_samples, n_dims = X.shape
    
    # Compute pairwise distances
    distances = pdist(X)
    
    if radius is None:
        # Use median nearest neighbor distance
        nn = NearestNeighbors(n_neighbors=2)
        nn.fit(X)
        dists, _ = nn.kneighbors(X)
        radius = np.median(dists[:, 1]) / 2
    
    # Greedy ball packing
    dist_matrix = squareform(distances)
    packed = []
    available = set(range(n_samples))
    
    while available:
        # Pick a random available point
        idx = min(available)
        packed.append(idx)
        
        # Remove points within 2*radius
        to_remove = set()
        for j in available:
            if dist_matrix[idx, j] < 2 * radius:
                to_remove.add(j)
        available -= to_remove
    
    n_balls = len(packed)
    
    # Estimate volume (n_balls * ball volume)
    # Volume of d-dimensional ball: π^(d/2) * r^d / Γ(d/2 + 1)
    effective_dim = min(10, n_dims)  # Use effective dimension
    ball_volume = (np.pi ** (effective_dim / 2)) * (radius ** effective_dim) / gamma(effective_dim / 2 + 1)
    estimated_volume = n_balls * ball_volume
    
    return {
        'packing_radius': float(radius),
        'n_packed_balls': n_balls,
        'packing_efficiency': n_balls / n_samples,
        'estimated_volume': float(estimated_volume),
        'effective_dimension': effective_dim
    }


# =============================================================================
# Metric Entropy (Covering & Packing Numbers)
# =============================================================================

def compute_covering_number(X: np.ndarray, epsilon: float) -> int:
    """
    Compute ε-covering number: minimum balls of radius ε to cover all points.
    Uses greedy set cover approximation.
    """
    n_samples = X.shape[0]
    dist_matrix = squareform(pdist(X))
    
    uncovered = set(range(n_samples))
    cover = []
    
    while uncovered:
        # Find point that covers most uncovered points
        best_idx = -1
        best_count = 0
        
        for i in range(n_samples):
            count = sum(1 for j in uncovered if dist_matrix[i, j] <= epsilon)
            if count > best_count:
                best_count = count
                best_idx = i
        
        if best_idx == -1 or best_count == 0:
            break
            
        cover.append(best_idx)
        
        # Remove covered points
        to_remove = {j for j in uncovered if dist_matrix[best_idx, j] <= epsilon}
        uncovered -= to_remove
    
    return len(cover)


def compute_packing_number(X: np.ndarray, epsilon: float) -> int:
    """
    Compute ε-packing number: maximum points with pairwise distance > ε.
    Uses greedy selection.
    """
    n_samples = X.shape[0]
    dist_matrix = squareform(pdist(X))
    
    packed = []
    available = set(range(n_samples))
    
    while available:
        idx = min(available)
        packed.append(idx)
        
        # Remove points within ε
        to_remove = {j for j in available if dist_matrix[idx, j] <= epsilon}
        available -= to_remove
    
    return len(packed)


def compute_metric_entropy(X: np.ndarray, 
                          n_scales: int = 10) -> Dict[str, Any]:
    """
    Compute metric entropy at multiple scales.
    
    Metric entropy H(ε) = log(N(ε)) where N(ε) is covering number.
    The slope of H(ε) vs log(1/ε) estimates intrinsic dimension.
    """
    # Compute distance statistics
    distances = pdist(X)
    min_dist = np.min(distances[distances > 0])
    max_dist = np.max(distances)
    
    # Generate epsilon values
    epsilons = np.logspace(np.log10(min_dist), np.log10(max_dist / 2), n_scales)
    
    covering_numbers = []
    packing_numbers = []
    
    for eps in epsilons:
        covering_numbers.append(compute_covering_number(X, eps))
        packing_numbers.append(compute_packing_number(X, eps))
    
    # Compute metric entropy
    metric_entropy = np.log2(np.array(covering_numbers) + 1)
    
    # Estimate dimension from slope
    log_inv_eps = np.log2(1.0 / epsilons)
    
    # Linear fit for dimension estimate
    valid = (metric_entropy > 0) & (log_inv_eps > 0)
    if np.sum(valid) >= 2:
        coeffs = np.polyfit(log_inv_eps[valid], metric_entropy[valid], 1)
        entropy_dimension = coeffs[0]
    else:
        entropy_dimension = 0.0
    
    return {
        'epsilons': epsilons.tolist(),
        'covering_numbers': covering_numbers,
        'packing_numbers': packing_numbers,
        'metric_entropy': metric_entropy.tolist(),
        'entropy_dimension': float(entropy_dimension),
        'min_distance': float(min_dist),
        'max_distance': float(max_dist)
    }


# =============================================================================
# Rate-Distortion Analysis
# =============================================================================

def compute_rate_distortion(X: np.ndarray, 
                           n_bits_range: List[int] = None) -> Dict[str, Any]:
    """
    Compute rate-distortion curve using k-means quantization.
    
    Rate = log2(k) bits
    Distortion = mean squared error from cluster centers
    """
    n_samples, n_dims = X.shape
    
    if n_bits_range is None:
        max_bits = int(np.log2(n_samples)) + 1
        n_bits_range = list(range(1, max_bits + 1))
    
    rates = []
    distortions = []
    codebook_sizes = []
    
    for n_bits in n_bits_range:
        k = min(2 ** n_bits, n_samples)
        
        # K-means quantization
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kmeans.fit(X)
        
        # Compute distortion (MSE)
        distances = cdist(X, kmeans.cluster_centers_)
        min_distances = np.min(distances, axis=1)
        mse = np.mean(min_distances ** 2)
        
        rates.append(n_bits)
        distortions.append(mse)
        codebook_sizes.append(k)
    
    # Compute rate-distortion efficiency
    # How much distortion reduction per bit?
    rd_efficiency = []
    for i in range(1, len(rates)):
        delta_d = distortions[i-1] - distortions[i]
        delta_r = rates[i] - rates[i-1]
        rd_efficiency.append(delta_d / delta_r if delta_r > 0 else 0)
    
    # Find "knee" point (where efficiency drops significantly)
    if len(rd_efficiency) > 1:
        efficiency_drop = np.diff(rd_efficiency)
        knee_idx = np.argmin(efficiency_drop) + 1 if len(efficiency_drop) > 0 else len(rates) // 2
        optimal_bits = rates[knee_idx]
    else:
        optimal_bits = rates[-1]
    
    return {
        'rates': rates,
        'distortions': distortions,
        'codebook_sizes': codebook_sizes,
        'rd_efficiency': rd_efficiency,
        'optimal_bits': int(optimal_bits),
        'optimal_codebook_size': 2 ** optimal_bits,
        'final_distortion': float(distortions[-1])
    }


# =============================================================================
# Information-Theoretic Capacity
# =============================================================================

def estimate_differential_entropy(X: np.ndarray) -> Dict[str, float]:
    """
    Estimate differential entropy of the data distribution.
    Uses k-NN entropy estimator (Kozachenko-Leonenko).
    """
    n_samples, n_dims = X.shape
    
    # k-NN entropy estimator
    k = max(1, int(np.sqrt(n_samples)))
    nn = NearestNeighbors(n_neighbors=k+1)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    # Distance to k-th neighbor (excluding self)
    rho = distances[:, k]
    
    # Kozachenko-Leonenko estimator
    # H = d * mean(log(rho)) + log(V_d) + log(n-1) - digamma(k)
    from scipy.special import digamma
    
    # Volume of unit ball in d dimensions
    log_vd = (n_dims / 2) * np.log(np.pi) - np.log(gamma(n_dims / 2 + 1))
    
    # Entropy estimate
    h_kl = n_dims * np.mean(np.log(rho + 1e-10)) + log_vd + np.log(n_samples - 1) - digamma(k)
    
    # Convert to bits
    h_bits = h_kl / np.log(2)
    
    # Gaussian entropy for comparison (upper bound)
    cov = np.cov(X.T)
    sign, logdet = np.linalg.slogdet(cov + 1e-10 * np.eye(n_dims))
    h_gaussian = 0.5 * (n_dims * np.log(2 * np.pi * np.e) + logdet) / np.log(2)
    
    return {
        'differential_entropy_nats': float(h_kl),
        'differential_entropy_bits': float(h_bits),
        'gaussian_entropy_bits': float(h_gaussian),
        'entropy_ratio': float(h_bits / h_gaussian) if h_gaussian > 0 else 0
    }


def estimate_effective_dimension(X: np.ndarray) -> Dict[str, float]:
    """
    Estimate effective dimension using multiple methods.
    """
    n_samples, n_dims = X.shape
    
    # 1. PCA-based
    pca = PCA()
    pca.fit(X)
    eigenvalues = pca.explained_variance_
    
    # Participation ratio
    participation_ratio = (np.sum(eigenvalues) ** 2) / (np.sum(eigenvalues ** 2) + 1e-10)
    
    # 95% variance threshold
    cumvar = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    dim_95 = np.searchsorted(cumvar, 0.95) + 1
    
    # 2. Two-NN estimator (from Phase 2)
    nn = NearestNeighbors(n_neighbors=3)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    
    r1 = distances[:, 1]
    r2 = distances[:, 2]
    mu = r2 / (r1 + 1e-10)
    
    # Filter valid ratios
    valid = (mu > 1) & (mu < 100)
    if np.sum(valid) > 0:
        dim_twonn = np.mean(np.log(mu[valid])) ** -1
    else:
        dim_twonn = n_dims
    
    # 3. Correlation dimension (box-counting style)
    distances = pdist(X)
    epsilons = np.logspace(-1, 1, 20) * np.median(distances)
    
    correlations = []
    for eps in epsilons:
        c = np.mean(distances < eps)
        correlations.append(c)
    
    correlations = np.array(correlations)
    valid = (correlations > 0.01) & (correlations < 0.99)
    if np.sum(valid) >= 2:
        log_eps = np.log(epsilons[valid])
        log_c = np.log(correlations[valid] + 1e-10)
        coeffs = np.polyfit(log_eps, log_c, 1)
        dim_correlation = coeffs[0]
    else:
        dim_correlation = participation_ratio
    
    return {
        'participation_ratio': float(participation_ratio),
        'dim_95_variance': int(dim_95),
        'dim_twonn': float(dim_twonn),
        'dim_correlation': float(dim_correlation),
        'effective_dim_mean': float(np.mean([participation_ratio, dim_95, dim_twonn]))
    }


def compute_encoding_capacity(X: np.ndarray, 
                             target_distortion: float = 0.1) -> Dict[str, float]:
    """
    Compute encoding capacity: bits needed per sample at target distortion.
    
    Capacity = log2(N) where N is number of distinguishable states.
    """
    n_samples, n_dims = X.shape
    
    # Get distance statistics
    distances = pdist(X)
    mean_dist = np.mean(distances)
    
    # Target resolution (distortion as fraction of mean distance)
    resolution = target_distortion * mean_dist
    
    # Covering number at this resolution
    n_cover = compute_covering_number(X, resolution)
    
    # Capacity in bits
    capacity_bits = np.log2(n_cover + 1)
    
    # Bits per dimension
    eff_dim = estimate_effective_dimension(X)['effective_dim_mean']
    bits_per_dim = capacity_bits / eff_dim if eff_dim > 0 else 0
    
    # Maximum capacity (if we used all samples)
    max_capacity = np.log2(n_samples)
    
    return {
        'resolution': float(resolution),
        'covering_number': n_cover,
        'capacity_bits': float(capacity_bits),
        'bits_per_dimension': float(bits_per_dim),
        'max_capacity_bits': float(max_capacity),
        'capacity_efficiency': float(capacity_bits / max_capacity) if max_capacity > 0 else 0
    }


# =============================================================================
# Comprehensive Capacity Analysis
# =============================================================================

@dataclass
class CapacityAnalysis:
    """Container for all capacity measurements."""
    category: str
    n_samples: int
    ambient_dim: int
    
    # Volume estimates
    volume: Dict[str, Any] = field(default_factory=dict)
    
    # Metric entropy
    metric_entropy: Dict[str, Any] = field(default_factory=dict)
    
    # Rate-distortion
    rate_distortion: Dict[str, Any] = field(default_factory=dict)
    
    # Information-theoretic
    differential_entropy: Dict[str, float] = field(default_factory=dict)
    effective_dimension: Dict[str, float] = field(default_factory=dict)
    encoding_capacity: Dict[str, float] = field(default_factory=dict)
    
    def get_summary_metrics(self) -> Dict[str, float]:
        """Get key summary metrics."""
        return {
            'n_samples': self.n_samples,
            'effective_dim': self.effective_dimension.get('effective_dim_mean', 0),
            'entropy_bits': self.differential_entropy.get('differential_entropy_bits', 0),
            'entropy_dimension': self.metric_entropy.get('entropy_dimension', 0),
            'optimal_bits': self.rate_distortion.get('optimal_bits', 0),
            'capacity_bits': self.encoding_capacity.get('capacity_bits', 0),
            'bits_per_dim': self.encoding_capacity.get('bits_per_dimension', 0)
        }
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'ambient_dim': self.ambient_dim,
            'volume': self.volume,
            'metric_entropy': {k: v if not isinstance(v, np.ndarray) else v.tolist() 
                             for k, v in self.metric_entropy.items()},
            'rate_distortion': self.rate_distortion,
            'differential_entropy': self.differential_entropy,
            'effective_dimension': self.effective_dimension,
            'encoding_capacity': self.encoding_capacity,
            'summary': self.get_summary_metrics()
        }


def analyze_capacity(data: ManifoldData, 
                    verbose: bool = True) -> CapacityAnalysis:
    """
    Run comprehensive capacity analysis on a category manifold.
    """
    X = data.embeddings
    n_samples, n_dims = X.shape
    
    analysis = CapacityAnalysis(
        category=data.category,
        n_samples=n_samples,
        ambient_dim=n_dims
    )
    
    if verbose:
        print(f"\nAnalyzing capacity for {data.category} ({n_samples} samples, {n_dims}D)")
    
    # 1. Volume estimation
    if verbose:
        print("  [1/5] Estimating volume...")
    analysis.volume = estimate_volume_ball_packing(X)
    
    # 2. Metric entropy
    if verbose:
        print("  [2/5] Computing metric entropy...")
    analysis.metric_entropy = compute_metric_entropy(X, n_scales=8)
    
    # 3. Rate-distortion
    if verbose:
        print("  [3/5] Computing rate-distortion...")
    analysis.rate_distortion = compute_rate_distortion(X)
    
    # 4. Differential entropy
    if verbose:
        print("  [4/5] Estimating differential entropy...")
    analysis.differential_entropy = estimate_differential_entropy(X)
    
    # 5. Effective dimension and encoding capacity
    if verbose:
        print("  [5/5] Computing encoding capacity...")
    analysis.effective_dimension = estimate_effective_dimension(X)
    analysis.encoding_capacity = compute_encoding_capacity(X)
    
    if verbose:
        summary = analysis.get_summary_metrics()
        print(f"  Results:")
        print(f"    Effective dimension: {summary['effective_dim']:.1f}")
        print(f"    Entropy: {summary['entropy_bits']:.1f} bits")
        print(f"    Capacity: {summary['capacity_bits']:.1f} bits")
        print(f"    Optimal codebook: {summary['optimal_bits']} bits")
    
    return analysis


# =============================================================================
# Cross-Category Capacity Comparison
# =============================================================================

def compare_category_capacities(category_data: Dict[str, ManifoldData],
                               verbose: bool = True) -> Dict[str, CapacityAnalysis]:
    """
    Analyze and compare encoding capacity across categories.
    """
    results = {}
    
    for i, (cat, data) in enumerate(category_data.items()):
        if verbose:
            print(f"\n[{i+1}/{len(category_data)}] {cat}")
        
        results[cat] = analyze_capacity(data, verbose=verbose)
    
    return results


# =============================================================================
# Outlier Detection
# =============================================================================

def detect_capacity_outliers(results: Dict[str, CapacityAnalysis],
                            z_threshold: float = 1.5) -> Dict[str, Any]:
    """
    Detect categories that are outliers in capacity metrics.
    
    Uses z-score to identify categories that deviate significantly from the mean.
    """
    categories = list(results.keys())
    metrics = {cat: results[cat].get_summary_metrics() for cat in categories}
    
    # Extract all metric values
    metric_names = ['capacity_bits', 'effective_dim', 'bits_per_dim', 
                   'entropy_dimension', 'optimal_bits']
    
    outliers = {
        'high': {},  # Unusually high values
        'low': {},   # Unusually low values
        'summary': {}
    }
    
    for metric in metric_names:
        values = np.array([metrics[cat].get(metric, 0) for cat in categories])
        
        if np.std(values) > 0:
            z_scores = (values - np.mean(values)) / np.std(values)
        else:
            z_scores = np.zeros_like(values)
        
        # Find outliers
        high_outliers = [(cat, float(values[i]), float(z_scores[i])) 
                        for i, cat in enumerate(categories) 
                        if z_scores[i] > z_threshold]
        low_outliers = [(cat, float(values[i]), float(z_scores[i])) 
                       for i, cat in enumerate(categories) 
                       if z_scores[i] < -z_threshold]
        
        if high_outliers:
            outliers['high'][metric] = sorted(high_outliers, key=lambda x: -x[2])
        if low_outliers:
            outliers['low'][metric] = sorted(low_outliers, key=lambda x: x[2])
    
    # Compute overall outlier score (how many metrics is each category an outlier in?)
    outlier_counts = {cat: 0 for cat in categories}
    outlier_details = {cat: [] for cat in categories}
    
    for direction in ['high', 'low']:
        for metric, cats in outliers[direction].items():
            for cat, val, z in cats:
                outlier_counts[cat] += 1
                outlier_details[cat].append((metric, direction, val, z))
    
    # Sort by outlier count
    sorted_outliers = sorted(outlier_counts.items(), key=lambda x: -x[1])
    
    outliers['summary'] = {
        'outlier_counts': dict(sorted_outliers),
        'most_outlying': sorted_outliers[0] if sorted_outliers else None,
        'outlier_details': outlier_details
    }
    
    return outliers


def compute_isolation_scores(results: Dict[str, CapacityAnalysis]) -> Dict[str, float]:
    """
    Compute isolation score for each category based on capacity metrics.
    Higher score = more different from other categories.
    """
    categories = list(results.keys())
    metrics = {cat: results[cat].get_summary_metrics() for cat in categories}
    
    # Build feature matrix
    feature_names = ['capacity_bits', 'effective_dim', 'bits_per_dim', 
                    'entropy_dimension', 'optimal_bits']
    
    X = np.array([[metrics[cat].get(f, 0) for f in feature_names] 
                  for cat in categories])
    
    # Normalize
    X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-10)
    
    # Compute mean distance to other categories
    from scipy.spatial.distance import cdist
    distances = cdist(X_norm, X_norm, metric='euclidean')
    
    # Isolation score = mean distance to all other categories
    isolation_scores = {}
    for i, cat in enumerate(categories):
        other_dists = [distances[i, j] for j in range(len(categories)) if i != j]
        isolation_scores[cat] = float(np.mean(other_dists))
    
    return isolation_scores


def categorize_manifolds(results: Dict[str, CapacityAnalysis]) -> Dict[str, List[str]]:
    """
    Categorize manifolds into groups based on capacity characteristics.
    """
    categories = list(results.keys())
    metrics = {cat: results[cat].get_summary_metrics() for cat in categories}
    
    # Extract values
    capacities = {cat: metrics[cat]['capacity_bits'] for cat in categories}
    dims = {cat: metrics[cat]['effective_dim'] for cat in categories}
    efficiencies = {cat: metrics[cat]['bits_per_dim'] for cat in categories}
    
    # Compute thresholds (median-based)
    cap_med = np.median(list(capacities.values()))
    dim_med = np.median(list(dims.values()))
    eff_med = np.median(list(efficiencies.values()))
    
    groups = {
        'high_capacity_high_dim': [],      # Large, complex manifolds
        'high_capacity_low_dim': [],       # Dense, efficient manifolds
        'low_capacity_high_dim': [],       # Sparse, spread out manifolds
        'low_capacity_low_dim': [],        # Small, simple manifolds
        'high_efficiency': [],             # Best bits per dimension
        'low_efficiency': [],              # Worst bits per dimension
        'outliers': []                     # Statistical outliers
    }
    
    # Detect outliers first
    outliers = detect_capacity_outliers(results)
    outlier_cats = set()
    for cat, count in outliers['summary']['outlier_counts'].items():
        if count >= 2:  # Outlier in 2+ metrics
            groups['outliers'].append(cat)
            outlier_cats.add(cat)
    
    # Categorize non-outliers
    for cat in categories:
        if cat in outlier_cats:
            continue
            
        cap = capacities[cat]
        dim = dims[cat]
        eff = efficiencies[cat]
        
        # Capacity-dimension quadrants
        if cap >= cap_med and dim >= dim_med:
            groups['high_capacity_high_dim'].append(cat)
        elif cap >= cap_med and dim < dim_med:
            groups['high_capacity_low_dim'].append(cat)
        elif cap < cap_med and dim >= dim_med:
            groups['low_capacity_high_dim'].append(cat)
        else:
            groups['low_capacity_low_dim'].append(cat)
        
        # Efficiency groups
        if eff > eff_med * 1.1:
            groups['high_efficiency'].append(cat)
        elif eff < eff_med * 0.9:
            groups['low_efficiency'].append(cat)
    
    return groups


def analyze_outlier_characteristics(results: Dict[str, CapacityAnalysis],
                                   outlier_cats: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Analyze what makes outlier categories different.
    """
    if not outlier_cats:
        return {}
    
    all_cats = list(results.keys())
    non_outliers = [c for c in all_cats if c not in outlier_cats]
    
    metrics = {cat: results[cat].get_summary_metrics() for cat in all_cats}
    
    # Compute mean for non-outliers
    non_outlier_means = {}
    for metric in ['capacity_bits', 'effective_dim', 'bits_per_dim', 'entropy_dimension']:
        values = [metrics[cat][metric] for cat in non_outliers]
        non_outlier_means[metric] = np.mean(values)
    
    # Analyze each outlier
    analysis = {}
    for cat in outlier_cats:
        m = metrics[cat]
        deviations = {}
        
        for metric, mean_val in non_outlier_means.items():
            val = m[metric]
            pct_diff = ((val - mean_val) / mean_val * 100) if mean_val != 0 else 0
            deviations[metric] = {
                'value': float(val),
                'mean': float(mean_val),
                'pct_difference': float(pct_diff),
                'direction': 'high' if val > mean_val else 'low'
            }
        
        # Determine primary characteristic
        max_deviation = max(deviations.items(), key=lambda x: abs(x[1]['pct_difference']))
        
        analysis[cat] = {
            'deviations': deviations,
            'primary_deviation': max_deviation[0],
            'primary_direction': max_deviation[1]['direction'],
            'primary_pct': max_deviation[1]['pct_difference']
        }
    
    return analysis


# =============================================================================
# Visualization (with outliers)
# =============================================================================

def plot_rate_distortion_curve(analysis: CapacityAnalysis,
                               save_path: Optional[str] = None):
    """Plot rate-distortion curve."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    rd = analysis.rate_distortion
    
    # 1. R-D curve
    ax1 = axes[0]
    ax1.plot(rd['rates'], rd['distortions'], 'b-o', linewidth=2, markersize=8)
    ax1.axvline(rd['optimal_bits'], color='r', linestyle='--', 
                label=f"Optimal: {rd['optimal_bits']} bits")
    ax1.set_xlabel('Rate (bits)')
    ax1.set_ylabel('Distortion (MSE)')
    ax1.set_title(f"Rate-Distortion: {analysis.category}")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # 2. R-D efficiency
    ax2 = axes[1]
    if rd['rd_efficiency']:
        ax2.bar(rd['rates'][1:], rd['rd_efficiency'], color='green', alpha=0.7,
               edgecolor='black')
        ax2.set_xlabel('Rate (bits)')
        ax2.set_ylabel('Efficiency (ΔD/Δbit)')
        ax2.set_title('Rate-Distortion Efficiency')
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f"Rate-Distortion Analysis: {analysis.category}", 
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_metric_entropy(analysis: CapacityAnalysis,
                       save_path: Optional[str] = None):
    """Plot metric entropy vs scale."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    me = analysis.metric_entropy
    epsilons = np.array(me['epsilons'])
    
    # 1. Covering/Packing numbers
    ax1 = axes[0]
    ax1.loglog(epsilons, me['covering_numbers'], 'b-o', label='Covering', linewidth=2)
    ax1.loglog(epsilons, me['packing_numbers'], 'r-s', label='Packing', linewidth=2)
    ax1.set_xlabel('ε (scale)')
    ax1.set_ylabel('Number')
    ax1.set_title('Covering & Packing Numbers')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Metric entropy (for dimension estimation)
    ax2 = axes[1]
    log_inv_eps = np.log2(1.0 / epsilons)
    metric_entropy = np.array(me['metric_entropy'])
    ax2.plot(log_inv_eps, metric_entropy, 'g-o', linewidth=2, markersize=8)
    
    # Fit line
    valid = metric_entropy > 0
    if np.sum(valid) >= 2:
        coeffs = np.polyfit(log_inv_eps[valid], metric_entropy[valid], 1)
        fit_line = np.polyval(coeffs, log_inv_eps)
        ax2.plot(log_inv_eps, fit_line, 'k--', 
                label=f'Slope (dim): {coeffs[0]:.2f}')
        ax2.legend()
    
    ax2.set_xlabel('log₂(1/ε)')
    ax2.set_ylabel('Metric Entropy (bits)')
    ax2.set_title(f'Entropy Dimension: {me["entropy_dimension"]:.2f}')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f"Metric Entropy Analysis: {analysis.category}",
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_capacity_comparison(results: Dict[str, CapacityAnalysis],
                            save_path: Optional[str] = None):
    """Compare encoding capacity across categories."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    categories = list(results.keys())
    n_cats = len(categories)
    
    # Extract metrics
    metrics = {cat: results[cat].get_summary_metrics() for cat in categories}
    
    # Sort by capacity
    sorted_cats = sorted(categories, key=lambda c: metrics[c]['capacity_bits'], reverse=True)
    
    colors = plt.cm.Set3(np.linspace(0, 1, n_cats))
    cat_colors = {cat: colors[i] for i, cat in enumerate(sorted_cats)}
    
    # 1. Capacity comparison
    ax1 = axes[0, 0]
    capacities = [metrics[cat]['capacity_bits'] for cat in sorted_cats]
    bars = ax1.barh(range(n_cats), capacities, color=[cat_colors[c] for c in sorted_cats],
                   edgecolor='black', alpha=0.7)
    ax1.set_yticks(range(n_cats))
    ax1.set_yticklabels(sorted_cats, fontsize=9)
    ax1.set_xlabel('Encoding Capacity (bits)')
    ax1.set_title('Encoding Capacity by Category')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # 2. Effective dimension
    ax2 = axes[0, 1]
    dims = [metrics[cat]['effective_dim'] for cat in sorted_cats]
    ax2.barh(range(n_cats), dims, color=[cat_colors[c] for c in sorted_cats],
            edgecolor='black', alpha=0.7)
    ax2.set_yticks(range(n_cats))
    ax2.set_yticklabels(sorted_cats, fontsize=9)
    ax2.set_xlabel('Effective Dimension')
    ax2.set_title('Effective Dimension by Category')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # 3. Bits per dimension (efficiency)
    ax3 = axes[1, 0]
    bpd = [metrics[cat]['bits_per_dim'] for cat in sorted_cats]
    ax3.barh(range(n_cats), bpd, color=[cat_colors[c] for c in sorted_cats],
            edgecolor='black', alpha=0.7)
    ax3.set_yticks(range(n_cats))
    ax3.set_yticklabels(sorted_cats, fontsize=9)
    ax3.set_xlabel('Bits per Dimension')
    ax3.set_title('Encoding Efficiency')
    ax3.grid(True, alpha=0.3, axis='x')
    
    # 4. Capacity vs Samples scatter
    ax4 = axes[1, 1]
    for cat in categories:
        m = metrics[cat]
        ax4.scatter(m['n_samples'], m['capacity_bits'], 
                   c=[cat_colors[cat]], s=150, alpha=0.7, 
                   edgecolors='black', label=cat)
    ax4.set_xlabel('Number of Samples')
    ax4.set_ylabel('Encoding Capacity (bits)')
    ax4.set_title('Capacity vs Sample Size')
    ax4.grid(True, alpha=0.3)
    
    # Add trend line
    samples = [metrics[cat]['n_samples'] for cat in categories]
    caps = [metrics[cat]['capacity_bits'] for cat in categories]
    if len(samples) > 2:
        z = np.polyfit(samples, caps, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(samples), max(samples), 100)
        ax4.plot(x_line, p(x_line), 'k--', alpha=0.5, label=f'Trend')
    
    plt.suptitle('Cross-Category Encoding Capacity Comparison',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_capacity_summary(results: Dict[str, CapacityAnalysis],
                         save_path: Optional[str] = None):
    """Create comprehensive capacity summary."""
    fig = plt.figure(figsize=(16, 12))
    
    categories = list(results.keys())
    metrics = {cat: results[cat].get_summary_metrics() for cat in categories}
    sorted_cats = sorted(categories, key=lambda c: metrics[c]['capacity_bits'], reverse=True)
    
    # Detect outliers for coloring
    outliers = detect_capacity_outliers(results)
    outlier_cats = set()
    for cat, count in outliers['summary']['outlier_counts'].items():
        if count >= 2:
            outlier_cats.add(cat)
    
    # Color scheme: outliers in red, others in viridis
    def get_color(cat, idx, total):
        if cat in outlier_cats:
            return 'crimson'
        return plt.cm.viridis(0.2 + 0.6 * idx / total)
    
    colors = [get_color(cat, i, len(sorted_cats)) for i, cat in enumerate(sorted_cats)]
    
    # 1. Capacity bar chart
    ax1 = fig.add_subplot(2, 3, 1)
    capacities = [metrics[cat]['capacity_bits'] for cat in sorted_cats]
    ax1.barh(range(len(sorted_cats)), capacities, color=colors, edgecolor='black')
    ax1.set_yticks(range(len(sorted_cats)))
    ax1.set_yticklabels([f"{'⚠ ' if cat in outlier_cats else ''}{cat}" for cat in sorted_cats], fontsize=8)
    ax1.set_xlabel('Capacity (bits)')
    ax1.set_title('Encoding Capacity')
    ax1.invert_yaxis()
    
    # 2. Dimension comparison
    ax2 = fig.add_subplot(2, 3, 2)
    dims = [metrics[cat]['effective_dim'] for cat in sorted_cats]
    ax2.barh(range(len(sorted_cats)), dims, color=colors, edgecolor='black')
    ax2.set_yticks(range(len(sorted_cats)))
    ax2.set_yticklabels([f"{'⚠ ' if cat in outlier_cats else ''}{cat}" for cat in sorted_cats], fontsize=8)
    ax2.set_xlabel('Effective Dimension')
    ax2.set_title('Effective Dimension')
    ax2.invert_yaxis()
    
    # 3. Entropy dimension
    ax3 = fig.add_subplot(2, 3, 3)
    ent_dims = [metrics[cat]['entropy_dimension'] for cat in sorted_cats]
    ax3.barh(range(len(sorted_cats)), ent_dims, color=colors, edgecolor='black')
    ax3.set_yticks(range(len(sorted_cats)))
    ax3.set_yticklabels([f"{'⚠ ' if cat in outlier_cats else ''}{cat}" for cat in sorted_cats], fontsize=8)
    ax3.set_xlabel('Entropy Dimension')
    ax3.set_title('Entropy Dimension')
    ax3.invert_yaxis()
    
    # 4. Capacity vs Dimension scatter (highlight outliers)
    ax4 = fig.add_subplot(2, 3, 4)
    for cat in categories:
        m = metrics[cat]
        color = 'crimson' if cat in outlier_cats else 'steelblue'
        marker = 'X' if cat in outlier_cats else 'o'
        size = 200 if cat in outlier_cats else 100
        ax4.scatter(m['effective_dim'], m['capacity_bits'], s=size, alpha=0.7,
                   c=color, marker=marker, edgecolors='black')
        ax4.annotate(cat[:8], (m['effective_dim'], m['capacity_bits']), fontsize=7)
    ax4.set_xlabel('Effective Dimension')
    ax4.set_ylabel('Capacity (bits)')
    ax4.set_title('Capacity vs Dimension (⚠ = outlier)')
    ax4.grid(True, alpha=0.3)
    
    # 5. Rate-distortion curves (overlay)
    ax5 = fig.add_subplot(2, 3, 5)
    for cat in sorted_cats[:6]:  # Top 6
        rd = results[cat].rate_distortion
        style = '--' if cat in outlier_cats else '-'
        ax5.plot(rd['rates'], rd['distortions'], style + 'o', label=cat[:10], alpha=0.7)
    ax5.set_xlabel('Rate (bits)')
    ax5.set_ylabel('Distortion')
    ax5.set_title('Rate-Distortion Curves')
    ax5.set_yscale('log')
    ax5.legend(fontsize=7)
    ax5.grid(True, alpha=0.3)
    
    # 6. Summary statistics with outlier info
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    # Compute summary stats
    all_caps = [metrics[cat]['capacity_bits'] for cat in categories]
    all_dims = [metrics[cat]['effective_dim'] for cat in categories]
    all_bpd = [metrics[cat]['bits_per_dim'] for cat in categories]
    
    # Outlier summary
    outlier_list = list(outlier_cats) if outlier_cats else ['None']
    
    summary_text = f"""
    ENCODING CAPACITY SUMMARY
    {'='*40}
    
    Categories analyzed: {len(categories)}
    
    CAPACITY STATISTICS:
    {'─'*40}
    Mean capacity: {np.mean(all_caps):.2f} bits
    Max capacity: {max(all_caps):.2f} bits ({sorted_cats[0]})
    Min capacity: {min(all_caps):.2f} bits ({sorted_cats[-1]})
    
    DIMENSION STATISTICS:
    {'─'*40}
    Mean effective dim: {np.mean(all_dims):.1f}
    Range: {min(all_dims):.1f} - {max(all_dims):.1f}
    
    EFFICIENCY:
    {'─'*40}
    Mean bits/dim: {np.mean(all_bpd):.3f}
    Max bits/dim: {max(all_bpd):.3f}
    
    OUTLIERS (⚠):
    {'─'*40}
    {', '.join(outlier_list)}
    
    Higher capacity = more distinct concepts
    Higher bits/dim = denser encoding
    """
    
    ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Manifold Encoding Capacity Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_outlier_analysis(results: Dict[str, CapacityAnalysis],
                         save_path: Optional[str] = None):
    """Visualize outlier categories and their characteristics."""
    
    # Detect outliers
    outliers = detect_capacity_outliers(results)
    isolation_scores = compute_isolation_scores(results)
    groups = categorize_manifolds(results)
    
    categories = list(results.keys())
    metrics = {cat: results[cat].get_summary_metrics() for cat in categories}
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Isolation scores
    ax1 = fig.add_subplot(2, 3, 1)
    sorted_by_isolation = sorted(isolation_scores.items(), key=lambda x: -x[1])
    cats = [x[0] for x in sorted_by_isolation]
    scores = [x[1] for x in sorted_by_isolation]
    
    # Color by outlier status
    outlier_cats = set(groups['outliers'])
    colors = ['crimson' if c in outlier_cats else 'steelblue' for c in cats]
    
    ax1.barh(range(len(cats)), scores, color=colors, edgecolor='black', alpha=0.7)
    ax1.set_yticks(range(len(cats)))
    ax1.set_yticklabels(cats, fontsize=8)
    ax1.set_xlabel('Isolation Score')
    ax1.set_title('Category Isolation (higher = more different)')
    ax1.axvline(np.mean(scores), color='red', linestyle='--', label='Mean')
    ax1.legend()
    ax1.invert_yaxis()
    
    # 2. Outlier count per category
    ax2 = fig.add_subplot(2, 3, 2)
    outlier_counts = outliers['summary']['outlier_counts']
    cats = list(outlier_counts.keys())
    counts = list(outlier_counts.values())
    colors = ['crimson' if c > 0 else 'lightgray' for c in counts]
    
    ax2.barh(range(len(cats)), counts, color=colors, edgecolor='black', alpha=0.7)
    ax2.set_yticks(range(len(cats)))
    ax2.set_yticklabels(cats, fontsize=8)
    ax2.set_xlabel('Number of Outlier Metrics')
    ax2.set_title('Outlier Metrics per Category')
    ax2.axvline(2, color='red', linestyle='--', label='Outlier threshold')
    ax2.legend()
    ax2.invert_yaxis()
    
    # 3. Capacity-Dimension quadrant plot
    ax3 = fig.add_subplot(2, 3, 3)
    
    cap_med = np.median([metrics[c]['capacity_bits'] for c in categories])
    dim_med = np.median([metrics[c]['effective_dim'] for c in categories])
    
    for cat in categories:
        m = metrics[cat]
        if cat in outlier_cats:
            color, marker, size = 'crimson', 'X', 200
        elif cat in groups['high_capacity_high_dim']:
            color, marker, size = 'green', 'o', 120
        elif cat in groups['high_capacity_low_dim']:
            color, marker, size = 'blue', 's', 120
        elif cat in groups['low_capacity_high_dim']:
            color, marker, size = 'orange', '^', 120
        else:
            color, marker, size = 'gray', 'o', 80
        
        ax3.scatter(m['effective_dim'], m['capacity_bits'], 
                   c=color, marker=marker, s=size, alpha=0.7, edgecolors='black')
        ax3.annotate(cat[:6], (m['effective_dim'], m['capacity_bits']), fontsize=6)
    
    ax3.axhline(cap_med, color='gray', linestyle='--', alpha=0.5)
    ax3.axvline(dim_med, color='gray', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Effective Dimension')
    ax3.set_ylabel('Capacity (bits)')
    ax3.set_title('Capacity-Dimension Quadrants')
    ax3.grid(True, alpha=0.3)
    
    # Add quadrant labels
    ax3.text(dim_med + 1, cap_med + 0.2, 'High-High', fontsize=8, color='green')
    ax3.text(dim_med - 6, cap_med + 0.2, 'High-Low', fontsize=8, color='blue')
    ax3.text(dim_med + 1, cap_med - 0.2, 'Low-High', fontsize=8, color='orange')
    ax3.text(dim_med - 6, cap_med - 0.2, 'Low-Low', fontsize=8, color='gray')
    
    # 4. Efficiency vs Capacity
    ax4 = fig.add_subplot(2, 3, 4)
    for cat in categories:
        m = metrics[cat]
        color = 'crimson' if cat in outlier_cats else 'steelblue'
        marker = 'X' if cat in outlier_cats else 'o'
        ax4.scatter(m['capacity_bits'], m['bits_per_dim'], 
                   c=color, marker=marker, s=150 if cat in outlier_cats else 100,
                   alpha=0.7, edgecolors='black')
        ax4.annotate(cat[:8], (m['capacity_bits'], m['bits_per_dim']), fontsize=7)
    
    ax4.set_xlabel('Capacity (bits)')
    ax4.set_ylabel('Efficiency (bits/dim)')
    ax4.set_title('Capacity vs Efficiency')
    ax4.grid(True, alpha=0.3)
    
    # 5. Group sizes
    ax5 = fig.add_subplot(2, 3, 5)
    group_names = ['high_cap\nhigh_dim', 'high_cap\nlow_dim', 
                   'low_cap\nhigh_dim', 'low_cap\nlow_dim', 'outliers']
    group_keys = ['high_capacity_high_dim', 'high_capacity_low_dim',
                  'low_capacity_high_dim', 'low_capacity_low_dim', 'outliers']
    group_sizes = [len(groups[k]) for k in group_keys]
    group_colors = ['green', 'blue', 'orange', 'gray', 'crimson']
    
    ax5.bar(group_names, group_sizes, color=group_colors, edgecolor='black', alpha=0.7)
    ax5.set_ylabel('Number of Categories')
    ax5.set_title('Category Distribution by Type')
    
    # Add category labels on bars
    for i, (k, size) in enumerate(zip(group_keys, group_sizes)):
        if size > 0:
            cats_in_group = groups[k][:3]  # Show first 3
            label = '\n'.join([c[:8] for c in cats_in_group])
            if len(groups[k]) > 3:
                label += '\n...'
            ax5.text(i, size + 0.1, label, ha='center', fontsize=6)
    
    # 6. Outlier details
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    if outlier_cats:
        outlier_analysis = analyze_outlier_characteristics(results, list(outlier_cats))
        
        details_text = "OUTLIER ANALYSIS\n" + "=" * 40 + "\n\n"
        
        for cat in outlier_cats:
            if cat in outlier_analysis:
                info = outlier_analysis[cat]
                details_text += f"⚠ {cat}:\n"
                details_text += f"  Primary: {info['primary_deviation']}\n"
                details_text += f"  Direction: {info['primary_direction']}\n"
                details_text += f"  Deviation: {info['primary_pct']:+.1f}%\n\n"
    else:
        details_text = "OUTLIER ANALYSIS\n" + "=" * 40 + "\n\n"
        details_text += "No significant outliers detected.\n\n"
        details_text += "All categories fall within normal ranges\n"
        details_text += "for capacity metrics."
    
    # Group summary
    details_text += "\nGROUP SUMMARY\n" + "─" * 40 + "\n"
    for name, key in zip(['High-High', 'High-Low', 'Low-High', 'Low-Low'],
                        ['high_capacity_high_dim', 'high_capacity_low_dim',
                         'low_capacity_high_dim', 'low_capacity_low_dim']):
        cats = groups[key]
        if cats:
            details_text += f"{name}: {', '.join(cats[:2])}"
            if len(cats) > 2:
                details_text += f" (+{len(cats)-2})"
            details_text += "\n"
    
    ax6.text(0.02, 0.98, details_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('Outlier and Category Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()
    
    return outliers, groups


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 8."""
    
    # Configuration
    RESULTS_DIR = "results"
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 8: MANIFOLD ENCODING CAPACITY")
    print("=" * 60)
    
    # Load category data
    from src.data_loader import BLESSLoader
    loader = BLESSLoader("data")
    all_categories = [cat for cat, count in loader.list_categories() if count >= 10]
    
    print(f"\nLoading {len(all_categories)} categories...")
    
    category_data = {}
    for cat in all_categories:
        data_path = f"{RESULTS_DIR}/{cat}_embeddings.npz"
        if Path(data_path).exists():
            category_data[cat] = ManifoldData.load(data_path)
    
    print(f"Loaded {len(category_data)} categories")
    
    # Analyze all categories
    print("\n" + "=" * 60)
    print("ANALYZING ENCODING CAPACITY")
    print("=" * 60)
    
    results = compare_category_capacities(category_data, verbose=True)
    
    # Print summary
    print("\n" + "=" * 60)
    print("CAPACITY RANKINGS")
    print("=" * 60)
    
    # Sort by capacity
    rankings = sorted(results.items(), 
                     key=lambda x: x[1].get_summary_metrics()['capacity_bits'],
                     reverse=True)
    
    print("\n{:<25} {:>10} {:>10} {:>10}".format(
        "Category", "Capacity", "Eff. Dim", "Bits/Dim"))
    print("-" * 60)
    
    for cat, analysis in rankings:
        m = analysis.get_summary_metrics()
        print("{:<25} {:>10.2f} {:>10.1f} {:>10.3f}".format(
            cat, m['capacity_bits'], m['effective_dim'], m['bits_per_dim']))
    
    # Save results
    result_data = {cat: analysis.to_dict() for cat, analysis in results.items()}
    result_path = f"{RESULTS_DIR}/encoding_capacity.json"
    with open(result_path, 'w') as f:
        json.dump(result_data, f, indent=2)
    print(f"\nSaved results to {result_path}")
    
    # Outlier analysis
    print("\n" + "=" * 60)
    print("OUTLIER ANALYSIS")
    print("=" * 60)
    
    outliers = detect_capacity_outliers(results)
    isolation_scores = compute_isolation_scores(results)
    groups = categorize_manifolds(results)
    
    print("\nIsolation Scores (higher = more different):")
    sorted_isolation = sorted(isolation_scores.items(), key=lambda x: -x[1])
    for cat, score in sorted_isolation[:5]:
        print(f"  {cat}: {score:.3f}")
    
    print("\nOutlier Categories (unusual in 2+ metrics):")
    if groups['outliers']:
        outlier_analysis = analyze_outlier_characteristics(results, groups['outliers'])
        for cat in groups['outliers']:
            info = outlier_analysis.get(cat, {})
            primary = info.get('primary_deviation', 'unknown')
            direction = info.get('primary_direction', '?')
            pct = info.get('primary_pct', 0)
            print(f"  ⚠ {cat}: {primary} is {direction} ({pct:+.1f}% from mean)")
    else:
        print("  None detected")
    
    print("\nCategory Groups:")
    for group_name, group_cats in groups.items():
        if group_cats and group_name != 'outliers':
            print(f"  {group_name}: {', '.join(group_cats)}")
    
    # Save outlier analysis
    outlier_data = {
        'outliers': outliers,
        'isolation_scores': isolation_scores,
        'groups': groups
    }
    outlier_path = f"{RESULTS_DIR}/capacity_outliers.json"
    with open(outlier_path, 'w') as f:
        json.dump(outlier_data, f, indent=2, default=str)
    print(f"\nSaved outlier analysis to {outlier_path}")
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    # Comprehensive summary
    plot_capacity_summary(results, save_path=f"{RESULTS_DIR}/capacity_summary.png")
    
    # Detailed comparison
    plot_capacity_comparison(results, save_path=f"{RESULTS_DIR}/capacity_comparison.png")
    
    # Outlier analysis
    plot_outlier_analysis(results, save_path=f"{RESULTS_DIR}/capacity_outliers.png")
    
    # Example detailed plots for top category
    top_cat = rankings[0][0]
    plot_rate_distortion_curve(results[top_cat], 
                              save_path=f"{RESULTS_DIR}/rate_distortion_example.png")
    plot_metric_entropy(results[top_cat],
                       save_path=f"{RESULTS_DIR}/metric_entropy_example.png")
    
    # Interpretation
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    
    metrics = {cat: results[cat].get_summary_metrics() for cat in results}
    all_caps = [m['capacity_bits'] for m in metrics.values()]
    all_dims = [m['effective_dim'] for m in metrics.values()]
    
    # Get outlier info
    n_outliers = len(groups['outliers'])
    outlier_names = ', '.join(groups['outliers']) if groups['outliers'] else 'None'
    
    print(f"""
    Encoding Capacity Analysis Results:
    
    1. WHAT IS ENCODING CAPACITY?
       - Bits needed to distinguish points on the manifold
       - Higher = manifold can represent more distinct concepts
       - Depends on volume, dimension, and point density
    
    2. KEY FINDINGS:
       - Mean capacity: {np.mean(all_caps):.2f} bits ({2**np.mean(all_caps):.0f} distinct states)
       - Highest: {rankings[0][0]} ({rankings[0][1].get_summary_metrics()['capacity_bits']:.2f} bits)
       - Lowest: {rankings[-1][0]} ({rankings[-1][1].get_summary_metrics()['capacity_bits']:.2f} bits)
    
    3. OUTLIER CATEGORIES:
       - Detected: {n_outliers} outlier(s)
       - Categories: {outlier_names}
       - These have unusual capacity characteristics
    
    4. CATEGORY GROUPS:
       - High-Cap High-Dim: {', '.join(groups['high_capacity_high_dim'][:3]) or 'None'}
       - High-Cap Low-Dim: {', '.join(groups['high_capacity_low_dim'][:3]) or 'None'}
       - Low-Cap High-Dim: {', '.join(groups['low_capacity_high_dim'][:3]) or 'None'}
       - Low-Cap Low-Dim: {', '.join(groups['low_capacity_low_dim'][:3]) or 'None'}
    
    5. PRACTICAL IMPLICATIONS:
       - Higher capacity categories can encode finer distinctions
       - Outliers may need special handling in applications
       - Rate-distortion shows optimal compression level
       - Metric entropy reveals scale-dependent structure
    
    6. APPLICATIONS:
       - Vocabulary expansion (which categories have room?)
       - Compression (optimal bits per word)
       - Semantic resolution (how fine are distinctions?)
       - Anomaly detection (outlier categories are unusual)
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 8 COMPLETE!")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    results = main()
