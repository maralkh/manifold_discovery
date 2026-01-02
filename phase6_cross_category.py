"""
Phase 6: Cross-Category Manifold Analysis

Analyzes and compares manifold properties across all semantic categories:
1. Batch analysis of all categories
2. Manifold signature extraction (fingerprint per category)
3. Category similarity based on geometric properties
4. Hierarchical clustering of categories
5. Discovery of super-categories and relationships

The goal is to answer: How do semantic categories relate geometrically?
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.stats import spearmanr, pearsonr
from sklearn.manifold import MDS, TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import warnings

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData, prepare_manifold_data
from phase2_intrinsic_dim import estimate_intrinsic_dimension, IntrinsicDimensionResult
from phase3_topology import analyze_topology, TopologicalAnalysisResult
from phase4_manifold_learning import run_manifold_learning, ManifoldLearningResult
from phase5_geometry import analyze_geometry, GeometricAnalysisResult

# Try UMAP for category space visualization
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False


# =============================================================================
# Category Manifold Signature
# =============================================================================

@dataclass
class ManifoldSignature:
    """
    A fingerprint of a category's manifold properties.
    Used for comparing categories.
    """
    category: str
    n_samples: int
    
    # Phase 2: Intrinsic dimension
    intrinsic_dim_mle: float = 0.0
    intrinsic_dim_pca95: float = 0.0
    dim_variance: float = 0.0  # How variable is local dimension
    
    # Phase 3: Topology
    betti_0: int = 1  # Connected components
    betti_1: int = 0  # Loops
    betti_2: int = 0  # Voids
    total_persistence: float = 0.0
    
    # Phase 4: Manifold learning
    best_method: str = ""
    trustworthiness: float = 0.0
    continuity: float = 0.0
    distance_correlation: float = 0.0
    
    # Phase 5: Geometry
    local_curvature: float = 0.0
    sectional_curvature: float = 0.0
    geodesic_ratio: float = 0.0
    convexity_score: float = 0.0
    density_uniformity: float = 0.0
    is_convex: bool = False
    is_spherical: bool = False
    
    def to_vector(self) -> np.ndarray:
        """Convert signature to feature vector for comparison."""
        return np.array([
            self.intrinsic_dim_mle,
            self.intrinsic_dim_pca95,
            self.dim_variance,
            self.betti_0,
            self.betti_1,
            self.betti_2,
            self.total_persistence,
            self.trustworthiness,
            self.continuity,
            self.distance_correlation,
            self.local_curvature,
            self.sectional_curvature,
            self.geodesic_ratio,
            self.convexity_score,
            self.density_uniformity,
            float(self.is_convex),
            float(self.is_spherical)
        ])
    
    @staticmethod
    def feature_names() -> List[str]:
        """Names of features in the vector."""
        return [
            'intrinsic_dim_mle', 'intrinsic_dim_pca95', 'dim_variance',
            'betti_0', 'betti_1', 'betti_2', 'total_persistence',
            'trustworthiness', 'continuity', 'distance_correlation',
            'local_curvature', 'sectional_curvature', 'geodesic_ratio',
            'convexity_score', 'density_uniformity',
            'is_convex', 'is_spherical'
        ]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'intrinsic_dim_mle': float(self.intrinsic_dim_mle),
            'intrinsic_dim_pca95': float(self.intrinsic_dim_pca95),
            'dim_variance': float(self.dim_variance),
            'betti_0': int(self.betti_0),
            'betti_1': int(self.betti_1),
            'betti_2': int(self.betti_2),
            'total_persistence': float(self.total_persistence),
            'best_method': self.best_method,
            'trustworthiness': float(self.trustworthiness),
            'continuity': float(self.continuity),
            'distance_correlation': float(self.distance_correlation),
            'local_curvature': float(self.local_curvature),
            'sectional_curvature': float(self.sectional_curvature),
            'geodesic_ratio': float(self.geodesic_ratio),
            'convexity_score': float(self.convexity_score),
            'density_uniformity': float(self.density_uniformity),
            'is_convex': bool(self.is_convex),
            'is_spherical': bool(self.is_spherical)
        }


def extract_signature(category: str,
                     dim_result: IntrinsicDimensionResult,
                     topo_result: TopologicalAnalysisResult,
                     ml_result: ManifoldLearningResult,
                     geom_result: GeometricAnalysisResult) -> ManifoldSignature:
    """Extract manifold signature from all phase results."""
    
    sig = ManifoldSignature(
        category=category,
        n_samples=dim_result.n_samples
    )
    
    # Phase 2
    sig.intrinsic_dim_mle = dim_result.mle_estimate
    sig.intrinsic_dim_pca95 = dim_result.pca_95
    if dim_result.mle_multiscale:
        sig.dim_variance = np.std(list(dim_result.mle_multiscale.values()))
    
    # Phase 3
    if topo_result.betti_at_median:
        sig.betti_0 = topo_result.betti_at_median[0] if len(topo_result.betti_at_median) > 0 else 1
        sig.betti_1 = topo_result.betti_at_median[1] if len(topo_result.betti_at_median) > 1 else 0
        sig.betti_2 = topo_result.betti_at_median[2] if len(topo_result.betti_at_median) > 2 else 0
    h0_stats = topo_result.statistics.get('H0', {})
    sig.total_persistence = h0_stats.get('total_persistence', 0)
    
    # Phase 4
    sig.best_method = ml_result.best_method
    if ml_result.best_method and ml_result.best_method in ml_result.metrics:
        best_metrics = ml_result.metrics[ml_result.best_method]
        sig.trustworthiness = best_metrics.get('trustworthiness', 0)
        sig.continuity = best_metrics.get('continuity', 0)
        sig.distance_correlation = best_metrics.get('distance_correlation', 0)
    
    # Phase 5
    sig.local_curvature = float(np.mean(geom_result.local_curvatures))
    sig.sectional_curvature = float(np.mean(geom_result.sectional_curvatures))
    sig.geodesic_ratio = geom_result.geodesic_analysis.get('mean_ratio', 1.0)
    sig.convexity_score = geom_result.convexity_test.get('convexity_score', 0)
    sig.density_uniformity = 1.0 - geom_result.density_analysis.get('cv', 1.0)
    sig.is_convex = geom_result.convexity_test.get('is_convex', False)
    sig.is_spherical = geom_result.sphere_test.get('is_spherical', False)
    
    return sig


# =============================================================================
# Batch Analysis
# =============================================================================

def analyze_category(category: str, 
                    data_dir: str = "data",
                    results_dir: str = "results",
                    verbose: bool = True) -> Tuple[ManifoldSignature, Dict[str, Any]]:
    """
    Run complete analysis pipeline on a single category.
    
    Returns:
        signature: ManifoldSignature for the category
        results: Dictionary with all phase results
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"ANALYZING: {category}")
        print(f"{'='*60}")
    
    # Phase 1: Prepare data
    if verbose:
        print("\n[Phase 1] Preparing data...")
    
    data_path = f"{results_dir}/{category}_embeddings.npz"
    if Path(data_path).exists():
        data = ManifoldData.load(data_path)
    else:
        data = prepare_manifold_data(
            category=category,
            dataset="bless",
            embedding_model="semantic",
            include_relations=True,
            data_dir=data_dir
        )
        data.save(data_path)
    
    if verbose:
        print(f"  Loaded {data.embeddings.shape[0]} words, {data.embeddings.shape[1]}D")
    
    # Phase 2: Intrinsic dimension
    if verbose:
        print("\n[Phase 2] Estimating intrinsic dimension...")
    dim_result = estimate_intrinsic_dimension(data, verbose=False)
    if verbose:
        print(f"  MLE estimate: {dim_result.mle_estimate:.1f}")
    
    # Phase 3: Topology
    if verbose:
        print("\n[Phase 3] Analyzing topology...")
    topo_result = analyze_topology(data, max_dim=2, subsample=50, verbose=False)
    if verbose:
        print(f"  Betti numbers: {topo_result.betti_at_median}")
    
    # Phase 4: Manifold learning
    if verbose:
        print("\n[Phase 4] Running manifold learning...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ml_result = run_manifold_learning(data, target_dim=2, k_neighbors=10, verbose=False)
    if verbose:
        print(f"  Best method: {ml_result.best_method}")
    
    # Phase 5: Geometry
    if verbose:
        print("\n[Phase 5] Characterizing geometry...")
    geom_result = analyze_geometry(data, k_neighbors=10, verbose=False)
    if verbose:
        print(f"  Shape: {geom_result.get_shape_classification()}")
    
    # Extract signature
    signature = extract_signature(category, dim_result, topo_result, ml_result, geom_result)
    
    results = {
        'data': data,
        'dimension': dim_result,
        'topology': topo_result,
        'manifold_learning': ml_result,
        'geometry': geom_result
    }
    
    return signature, results


def analyze_all_categories(categories: Optional[List[str]] = None,
                          data_dir: str = "data",
                          results_dir: str = "results",
                          verbose: bool = True) -> Dict[str, ManifoldSignature]:
    """
    Run analysis on all categories and extract signatures.
    """
    from src.data_loader import BLESSLoader
    
    loader = BLESSLoader(data_dir)
    
    if categories is None:
        categories = [cat for cat, _ in loader.list_categories()]
    
    signatures = {}
    
    for i, category in enumerate(categories):
        if verbose:
            print(f"\n[{i+1}/{len(categories)}] Processing {category}...")
        
        try:
            sig, _ = analyze_category(category, data_dir, results_dir, verbose=verbose)
            signatures[category] = sig
        except Exception as e:
            print(f"  ERROR: {str(e)[:50]}")
            continue
    
    return signatures


# =============================================================================
# Cross-Category Analysis
# =============================================================================

@dataclass
class CrossCategoryAnalysis:
    """Container for cross-category analysis results."""
    
    signatures: Dict[str, ManifoldSignature] = field(default_factory=dict)
    
    # Feature matrix
    categories: List[str] = field(default_factory=list)
    feature_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    feature_names: List[str] = field(default_factory=list)
    
    # Similarity/distance
    similarity_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    distance_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Clustering
    cluster_labels: np.ndarray = field(default_factory=lambda: np.array([]))
    n_clusters: int = 0
    linkage_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # 2D embedding of category space
    category_embedding: np.ndarray = field(default_factory=lambda: np.array([]))
    
    def get_similar_categories(self, category: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Find most similar categories to given category."""
        if category not in self.categories:
            return []
        
        idx = self.categories.index(category)
        similarities = self.similarity_matrix[idx]
        
        # Sort by similarity (excluding self)
        sorted_idx = np.argsort(similarities)[::-1]
        
        results = []
        for i in sorted_idx:
            if self.categories[i] != category:
                results.append((self.categories[i], float(similarities[i])))
            if len(results) >= top_k:
                break
        
        return results
    
    def get_cluster_members(self, cluster_id: int) -> List[str]:
        """Get categories in a cluster."""
        return [cat for cat, label in zip(self.categories, self.cluster_labels) 
                if label == cluster_id]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'categories': self.categories,
            'n_clusters': self.n_clusters,
            'cluster_assignments': {
                cat: int(label) for cat, label in zip(self.categories, self.cluster_labels)
            },
            'clusters': {
                i: self.get_cluster_members(i) for i in range(self.n_clusters)
            },
            'signatures': {cat: sig.to_dict() for cat, sig in self.signatures.items()}
        }


def compute_cross_category_analysis(signatures: Dict[str, ManifoldSignature],
                                   n_clusters: Optional[int] = None) -> CrossCategoryAnalysis:
    """
    Compute cross-category analysis from signatures.
    """
    analysis = CrossCategoryAnalysis(signatures=signatures)
    
    # Build feature matrix
    analysis.categories = list(signatures.keys())
    analysis.feature_names = ManifoldSignature.feature_names()
    
    vectors = [signatures[cat].to_vector() for cat in analysis.categories]
    analysis.feature_matrix = np.array(vectors)
    
    # Normalize features
    scaler = StandardScaler()
    normalized = scaler.fit_transform(analysis.feature_matrix)
    
    # Compute similarity matrix (correlation-based)
    n_cats = len(analysis.categories)
    analysis.similarity_matrix = np.zeros((n_cats, n_cats))
    
    for i in range(n_cats):
        for j in range(n_cats):
            if i == j:
                analysis.similarity_matrix[i, j] = 1.0
            else:
                corr, _ = pearsonr(normalized[i], normalized[j])
                analysis.similarity_matrix[i, j] = corr
    
    # Compute distance matrix
    analysis.distance_matrix = squareform(pdist(normalized, metric='euclidean'))
    
    # Hierarchical clustering
    analysis.linkage_matrix = linkage(normalized, method='ward')
    
    # Determine optimal number of clusters
    if n_clusters is None:
        # Use silhouette score to find optimal k
        best_k, best_score = 2, -1
        for k in range(2, min(8, n_cats)):
            labels = fcluster(analysis.linkage_matrix, k, criterion='maxclust')
            if len(np.unique(labels)) > 1:
                score = silhouette_score(normalized, labels)
                if score > best_score:
                    best_k, best_score = k, score
        n_clusters = best_k
    
    analysis.n_clusters = n_clusters
    analysis.cluster_labels = fcluster(analysis.linkage_matrix, n_clusters, criterion='maxclust')
    
    # 2D embedding of category space
    if n_cats > 2:
        if UMAP_AVAILABLE and n_cats > 10:
            reducer = umap.UMAP(n_components=2, n_neighbors=min(5, n_cats-1), 
                               random_state=42, min_dist=0.3)
            analysis.category_embedding = reducer.fit_transform(normalized)
        else:
            # Use MDS for smaller datasets
            mds = MDS(n_components=2, dissimilarity='euclidean', random_state=42,
                     normalized_stress='auto')
            analysis.category_embedding = mds.fit_transform(normalized)
    else:
        analysis.category_embedding = normalized[:, :2]
    
    return analysis


# =============================================================================
# Relationship Discovery
# =============================================================================

def discover_super_categories(analysis: CrossCategoryAnalysis) -> Dict[str, List[str]]:
    """
    Discover super-categories based on manifold similarity.
    """
    super_cats = {}
    
    for cluster_id in range(1, analysis.n_clusters + 1):
        members = analysis.get_cluster_members(cluster_id)
        if members:
            # Name the super-category based on common properties
            super_name = _infer_super_category_name(members, analysis.signatures)
            super_cats[super_name] = members
    
    return super_cats


def _infer_super_category_name(members: List[str], 
                               signatures: Dict[str, ManifoldSignature]) -> str:
    """Infer a name for a super-category based on member properties."""
    
    # Check for known semantic groupings
    animals = {'ground_mammal', 'bird', 'insect', 'amphibian_reptile', 
               'sea_mammal', 'water_animal'}
    plants = {'tree', 'fruit', 'vegetable'}
    artifacts = {'tool', 'furniture', 'clothing', 'appliance', 'vehicle', 
                'building', 'container', 'musical_instrument'}
    
    member_set = set(members)
    
    # Check overlap with known groups
    animal_overlap = len(member_set & animals) / len(member_set) if member_set else 0
    plant_overlap = len(member_set & plants) / len(member_set) if member_set else 0
    artifact_overlap = len(member_set & artifacts) / len(member_set) if member_set else 0
    
    if animal_overlap > 0.5:
        return "Animals"
    elif plant_overlap > 0.5:
        return "Plants"
    elif artifact_overlap > 0.5:
        return "Artifacts"
    
    # Use geometric properties
    avg_curvature = np.mean([signatures[m].sectional_curvature for m in members])
    avg_convexity = np.mean([signatures[m].convexity_score for m in members])
    
    if avg_convexity > 0.9:
        return "Highly_Convex"
    elif avg_curvature > 1.3:
        return "Curved"
    else:
        return f"Cluster_{len(members)}"


def find_category_relationships(analysis: CrossCategoryAnalysis,
                               threshold: float = 0.7) -> List[Dict[str, Any]]:
    """
    Find significant relationships between categories.
    """
    relationships = []
    
    for i, cat1 in enumerate(analysis.categories):
        for j, cat2 in enumerate(analysis.categories):
            if i >= j:
                continue
            
            sim = analysis.similarity_matrix[i, j]
            
            if sim > threshold:
                # Analyze what makes them similar
                sig1 = analysis.signatures[cat1]
                sig2 = analysis.signatures[cat2]
                
                shared_props = []
                
                # Check which properties are similar
                if abs(sig1.intrinsic_dim_mle - sig2.intrinsic_dim_mle) < 5:
                    shared_props.append("similar_dimension")
                if abs(sig1.sectional_curvature - sig2.sectional_curvature) < 0.2:
                    shared_props.append("similar_curvature")
                if sig1.is_convex == sig2.is_convex:
                    shared_props.append("same_convexity")
                if sig1.best_method == sig2.best_method:
                    shared_props.append(f"best_method_{sig1.best_method}")
                
                relationships.append({
                    'category1': cat1,
                    'category2': cat2,
                    'similarity': float(sim),
                    'shared_properties': shared_props,
                    'same_cluster': analysis.cluster_labels[i] == analysis.cluster_labels[j]
                })
    
    # Sort by similarity
    relationships.sort(key=lambda x: x['similarity'], reverse=True)
    
    return relationships


def compute_feature_importance(analysis: CrossCategoryAnalysis) -> Dict[str, float]:
    """
    Compute which features contribute most to category differentiation.
    """
    # Use variance of each feature
    variances = np.var(analysis.feature_matrix, axis=0)
    total_var = np.sum(variances)
    
    importance = {}
    for name, var in zip(analysis.feature_names, variances):
        importance[name] = float(var / total_var) if total_var > 0 else 0
    
    # Sort by importance
    return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))


# =============================================================================
# Visualization
# =============================================================================

def plot_category_dendrogram(analysis: CrossCategoryAnalysis,
                            save_path: Optional[str] = None):
    """Plot hierarchical clustering dendrogram."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    dendrogram(
        analysis.linkage_matrix,
        labels=analysis.categories,
        leaf_rotation=45,
        leaf_font_size=10,
        ax=ax
    )
    
    ax.set_title('Category Hierarchy (Ward Linkage)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Category')
    ax.set_ylabel('Distance')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_category_similarity_matrix(analysis: CrossCategoryAnalysis,
                                   save_path: Optional[str] = None):
    """Plot category similarity heatmap."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Reorder by cluster
    order = np.argsort(analysis.cluster_labels)
    reordered_sim = analysis.similarity_matrix[order][:, order]
    reordered_cats = [analysis.categories[i] for i in order]
    
    im = ax.imshow(reordered_sim, cmap='RdYlBu', vmin=-1, vmax=1)
    
    ax.set_xticks(range(len(reordered_cats)))
    ax.set_yticks(range(len(reordered_cats)))
    ax.set_xticklabels(reordered_cats, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(reordered_cats, fontsize=9)
    
    plt.colorbar(im, ax=ax, label='Correlation')
    ax.set_title('Category Similarity Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_category_embedding(analysis: CrossCategoryAnalysis,
                           save_path: Optional[str] = None):
    """Plot 2D embedding of category space."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Color by cluster
    colors = plt.cm.Set2(np.linspace(0, 1, analysis.n_clusters))
    cluster_colors = [colors[label - 1] for label in analysis.cluster_labels]
    
    scatter = ax.scatter(
        analysis.category_embedding[:, 0],
        analysis.category_embedding[:, 1],
        c=cluster_colors,
        s=200,
        alpha=0.7,
        edgecolors='white',
        linewidth=2
    )
    
    # Add labels
    for i, cat in enumerate(analysis.categories):
        ax.annotate(
            cat,
            (analysis.category_embedding[i, 0], analysis.category_embedding[i, 1]),
            fontsize=9,
            fontweight='bold',
            xytext=(5, 5),
            textcoords='offset points'
        )
    
    ax.set_xlabel('Dimension 1')
    ax.set_ylabel('Dimension 2')
    ax.set_title('Category Space (by Manifold Properties)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Legend for clusters
    handles = [plt.scatter([], [], c=[colors[i]], s=100, label=f'Cluster {i+1}')
               for i in range(analysis.n_clusters)]
    ax.legend(handles=handles, loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_feature_comparison(analysis: CrossCategoryAnalysis,
                           features: List[str] = None,
                           save_path: Optional[str] = None):
    """Plot feature comparison across categories."""
    if features is None:
        features = ['intrinsic_dim_mle', 'sectional_curvature', 
                   'convexity_score', 'trustworthiness']
    
    n_features = len(features)
    fig, axes = plt.subplots(1, n_features, figsize=(4*n_features, 6))
    
    if n_features == 1:
        axes = [axes]
    
    # Sort categories by cluster
    order = np.argsort(analysis.cluster_labels)
    sorted_cats = [analysis.categories[i] for i in order]
    
    colors = plt.cm.Set2(np.linspace(0, 1, analysis.n_clusters))
    bar_colors = [colors[analysis.cluster_labels[i] - 1] for i in order]
    
    for ax, feature in zip(axes, features):
        # Get feature values
        feat_idx = analysis.feature_names.index(feature)
        values = [analysis.feature_matrix[i, feat_idx] for i in order]
        
        bars = ax.barh(range(len(sorted_cats)), values, color=bar_colors, 
                      edgecolor='black', alpha=0.7)
        ax.set_yticks(range(len(sorted_cats)))
        ax.set_yticklabels(sorted_cats, fontsize=8)
        ax.set_xlabel(feature.replace('_', ' ').title())
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle('Feature Comparison Across Categories', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_cross_category_summary(analysis: CrossCategoryAnalysis,
                               save_path: Optional[str] = None):
    """Create comprehensive cross-category summary."""
    fig = plt.figure(figsize=(18, 14))
    
    # 1. Category embedding
    ax1 = fig.add_subplot(2, 3, 1)
    colors = plt.cm.Set2(np.linspace(0, 1, analysis.n_clusters))
    cluster_colors = [colors[label - 1] for label in analysis.cluster_labels]
    ax1.scatter(analysis.category_embedding[:, 0], analysis.category_embedding[:, 1],
               c=cluster_colors, s=150, alpha=0.7, edgecolors='white')
    for i, cat in enumerate(analysis.categories):
        ax1.annotate(cat, (analysis.category_embedding[i, 0], analysis.category_embedding[i, 1]),
                    fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax1.set_title('Category Space')
    ax1.grid(True, alpha=0.3)
    
    # 2. Similarity heatmap
    ax2 = fig.add_subplot(2, 3, 2)
    order = np.argsort(analysis.cluster_labels)
    reordered_sim = analysis.similarity_matrix[order][:, order]
    im = ax2.imshow(reordered_sim, cmap='RdYlBu', vmin=-1, vmax=1)
    ax2.set_title('Similarity Matrix')
    plt.colorbar(im, ax=ax2)
    
    # 3. Dendrogram
    ax3 = fig.add_subplot(2, 3, 3)
    dendrogram(analysis.linkage_matrix, labels=analysis.categories,
              leaf_rotation=90, leaf_font_size=7, ax=ax3)
    ax3.set_title('Hierarchy')
    
    # 4. Feature importance
    ax4 = fig.add_subplot(2, 3, 4)
    importance = compute_feature_importance(analysis)
    top_features = list(importance.keys())[:8]
    top_values = [importance[f] for f in top_features]
    ax4.barh(range(len(top_features)), top_values, color='steelblue', alpha=0.7)
    ax4.set_yticks(range(len(top_features)))
    ax4.set_yticklabels([f.replace('_', ' ')[:15] for f in top_features], fontsize=8)
    ax4.set_xlabel('Importance')
    ax4.set_title('Feature Importance')
    ax4.grid(True, alpha=0.3, axis='x')
    
    # 5. Cluster composition
    ax5 = fig.add_subplot(2, 3, 5)
    cluster_sizes = [np.sum(analysis.cluster_labels == i+1) for i in range(analysis.n_clusters)]
    ax5.bar(range(1, analysis.n_clusters+1), cluster_sizes, 
           color=[colors[i] for i in range(analysis.n_clusters)], alpha=0.7, edgecolor='black')
    ax5.set_xlabel('Cluster')
    ax5.set_ylabel('Number of Categories')
    ax5.set_title('Cluster Sizes')
    ax5.set_xticks(range(1, analysis.n_clusters+1))
    
    # 6. Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    super_cats = discover_super_categories(analysis)
    super_cat_text = '\n'.join([f"  {name}: {', '.join(members[:3])}{'...' if len(members) > 3 else ''}"
                                for name, members in super_cats.items()])
    
    relationships = find_category_relationships(analysis, threshold=0.8)
    top_pairs = relationships[:3]
    pairs_text = '\n'.join([f"  {r['category1']} ↔ {r['category2']} ({r['similarity']:.2f})"
                           for r in top_pairs])
    
    summary_text = f"""
    CROSS-CATEGORY ANALYSIS SUMMARY
    {'='*45}
    
    Categories analyzed: {len(analysis.categories)}
    Clusters found: {analysis.n_clusters}
    
    DISCOVERED SUPER-CATEGORIES:
    {'─'*45}
{super_cat_text}
    
    MOST SIMILAR PAIRS:
    {'─'*45}
{pairs_text}
    
    TOP DIFFERENTIATING FEATURES:
    {'─'*45}
    {', '.join(list(importance.keys())[:4])}
    """
    
    ax6.text(0.02, 0.98, summary_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Cross-Category Manifold Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 6 analysis."""
    
    # Configuration
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 6: CROSS-CATEGORY MANIFOLD ANALYSIS")
    print("=" * 60)
    
    # Get all categories
    from src.data_loader import BLESSLoader
    loader = BLESSLoader(DATA_DIR)
    all_categories = [cat for cat, _ in loader.list_categories()]
    
    print(f"\nFound {len(all_categories)} categories:")
    for cat, count in loader.list_categories():
        print(f"  - {cat}: {count} words")
    
    # Analyze all categories
    print("\n" + "=" * 60)
    print("ANALYZING ALL CATEGORIES")
    print("=" * 60)
    
    signatures = analyze_all_categories(
        categories=all_categories,
        data_dir=DATA_DIR,
        results_dir=RESULTS_DIR,
        verbose=True
    )
    
    print(f"\nSuccessfully analyzed {len(signatures)} categories")
    
    # Cross-category analysis
    print("\n" + "=" * 60)
    print("COMPUTING CROSS-CATEGORY RELATIONSHIPS")
    print("=" * 60)
    
    analysis = compute_cross_category_analysis(signatures)
    
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    print(f"\nClusters found: {analysis.n_clusters}")
    for i in range(1, analysis.n_clusters + 1):
        members = analysis.get_cluster_members(i)
        print(f"\n  Cluster {i}: {members}")
    
    # Super-categories
    super_cats = discover_super_categories(analysis)
    print("\n\nDiscovered Super-Categories:")
    for name, members in super_cats.items():
        print(f"  {name}: {members}")
    
    # Top relationships
    relationships = find_category_relationships(analysis, threshold=0.6)
    print("\n\nTop Category Relationships (similarity > 0.6):")
    for r in relationships[:10]:
        print(f"  {r['category1']} ↔ {r['category2']}: {r['similarity']:.3f}")
        if r['shared_properties']:
            print(f"    Shared: {', '.join(r['shared_properties'])}")
    
    # Feature importance
    importance = compute_feature_importance(analysis)
    print("\n\nMost Important Differentiating Features:")
    for feat, imp in list(importance.items())[:5]:
        print(f"  {feat}: {imp:.3f}")
    
    # Save results
    result_path = f"{RESULTS_DIR}/cross_category_analysis.json"
    with open(result_path, 'w') as f:
        json.dump(analysis.to_dict(), f, indent=2)
    print(f"\nSaved results to {result_path}")
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    plot_cross_category_summary(analysis,
                               save_path=f"{RESULTS_DIR}/cross_category_summary.png")
    
    plot_category_dendrogram(analysis,
                            save_path=f"{RESULTS_DIR}/category_dendrogram.png")
    
    plot_category_similarity_matrix(analysis,
                                   save_path=f"{RESULTS_DIR}/category_similarity.png")
    
    plot_category_embedding(analysis,
                           save_path=f"{RESULTS_DIR}/category_embedding.png")
    
    # Interpretation
    print("\n" + "=" * 60)
    print("INTERPRETATION")
    print("=" * 60)
    
    print(f"""
    Cross-Category Manifold Analysis Results:
    
    1. CATEGORY CLUSTERING:
       - {len(signatures)} categories analyzed
       - {analysis.n_clusters} natural clusters discovered
       - Categories cluster by geometric similarity, not just semantic!
    
    2. SUPER-CATEGORIES:
       {chr(10).join(f'       - {name}: {len(members)} members' for name, members in super_cats.items())}
    
    3. KEY INSIGHTS:
       - Categories with similar manifold geometry often share semantic properties
       - The most differentiating features are: {', '.join(list(importance.keys())[:3])}
       - Most similar pairs suggest hidden semantic connections
    
    4. IMPLICATIONS:
       - Geometric properties capture semantic structure
       - Manifold analysis can reveal category relationships
       - Similar geometry may indicate similar cognitive organization
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 6 COMPLETE!")
    print("=" * 60)
    
    return analysis


if __name__ == "__main__":
    analysis = main()
