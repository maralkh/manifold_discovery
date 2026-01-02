"""
Phase 1: Data Preparation for Manifold Discovery

This script:
1. Loads semantic category data (BLESS dataset)
2. Extracts word embeddings
3. Prepares data structure for manifold analysis
4. Provides basic statistics and visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import json

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.data_loader import BLESSLoader, CategoryNormsLoader, load_dataset
from src.embeddings import load_embeddings, CompactEmbeddingLoader


@dataclass
class ManifoldData:
    """
    Container for word embedding data prepared for manifold analysis.
    """
    embeddings: np.ndarray          # (n_words, embedding_dim)
    words: List[str]                 # Word labels
    category: str                    # Semantic category
    embedding_model: str             # Source model name
    missing_words: List[str]         # Words not found in vocabulary
    
    @property
    def n_samples(self) -> int:
        return self.embeddings.shape[0]
    
    @property
    def embedding_dim(self) -> int:
        return self.embeddings.shape[1]
    
    def save(self, path: str):
        """Save to npz file."""
        np.savez(
            path,
            embeddings=self.embeddings,
            words=np.array(self.words),
            category=self.category,
            embedding_model=self.embedding_model,
            missing_words=np.array(self.missing_words)
        )
        print(f"Saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'ManifoldData':
        """Load from npz file."""
        data = np.load(path, allow_pickle=True)
        return cls(
            embeddings=data['embeddings'],
            words=list(data['words']),
            category=str(data['category']),
            embedding_model=str(data['embedding_model']),
            missing_words=list(data['missing_words'])
        )
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            f"ManifoldData Summary",
            f"=" * 40,
            f"Category: {self.category}",
            f"Embedding model: {self.embedding_model}",
            f"Samples: {self.n_samples}",
            f"Embedding dimension: {self.embedding_dim}",
            f"Missing words: {len(self.missing_words)}",
        ]
        if self.missing_words:
            lines.append(f"  → {self.missing_words[:5]}{'...' if len(self.missing_words) > 5 else ''}")
        return '\n'.join(lines)
    
    def basic_statistics(self) -> Dict[str, Any]:
        """Compute basic statistics of the embedding space."""
        
        # Norms
        norms = np.linalg.norm(self.embeddings, axis=1)
        
        # Pairwise distances
        from sklearn.metrics import pairwise_distances
        distances = pairwise_distances(self.embeddings, metric='euclidean')
        upper_tri = distances[np.triu_indices_from(distances, k=1)]
        
        # Cosine similarities
        normalized = self.embeddings / norms[:, np.newaxis]
        cosine_sim = normalized @ normalized.T
        cosine_upper = cosine_sim[np.triu_indices_from(cosine_sim, k=1)]
        
        # PCA variance explained
        from sklearn.decomposition import PCA
        pca = PCA()
        pca.fit(self.embeddings)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        dim_90 = np.argmax(cumvar >= 0.90) + 1
        dim_95 = np.argmax(cumvar >= 0.95) + 1
        dim_99 = np.argmax(cumvar >= 0.99) + 1
        
        return {
            'norm_mean': float(norms.mean()),
            'norm_std': float(norms.std()),
            'distance_mean': float(upper_tri.mean()),
            'distance_std': float(upper_tri.std()),
            'cosine_sim_mean': float(cosine_upper.mean()),
            'cosine_sim_std': float(cosine_upper.std()),
            'pca_dim_90': int(dim_90),
            'pca_dim_95': int(dim_95),
            'pca_dim_99': int(dim_99),
            'variance_explained': pca.explained_variance_ratio_.tolist()
        }


def prepare_manifold_data(
    category: str,
    dataset: str = "bless",
    embedding_model: str = "glove-wiki-gigaword-100",
    include_relations: bool = False,
    data_dir: str = "data"
) -> ManifoldData:
    """
    Prepare embedding data for a semantic category.
    
    Args:
        category: Semantic category name (e.g., 'ground_mammal', 'vehicle')
        dataset: 'bless' or 'category_norms'
        embedding_model: Embedding model name
        include_relations: Include related words (coord relations) for richer data
        data_dir: Data directory
    
    Returns:
        ManifoldData object ready for analysis
    """
    print(f"\n{'='*50}")
    print(f"Preparing data for category: {category}")
    print(f"{'='*50}\n")
    
    # Load dataset
    print("Step 1: Loading dataset...")
    loader = load_dataset(dataset, data_dir)
    
    if dataset == "bless":
        if include_relations:
            words = list(loader.get_all_words_with_relations(category))
        else:
            words = loader.get_category_words(category)
    else:
        words = loader.get_category_words(category)
    
    print(f"  Found {len(words)} words in category '{category}'")
    print(f"  Sample words: {words[:8]}")
    
    # Load embeddings
    print(f"\nStep 2: Loading embeddings ({embedding_model})...")
    if embedding_model == "semantic":
        from src.embeddings import SemanticCategoryEmbedding
        emb_loader = SemanticCategoryEmbedding(dim=100, data_dir=data_dir)
    else:
        emb_loader = CompactEmbeddingLoader(embedding_model, data_dir)
    
    # Extract embeddings
    print("\nStep 3: Extracting word vectors...")
    embeddings, found_words, missing_words = emb_loader.get_embeddings(words)
    
    print(f"  Found embeddings for {len(found_words)}/{len(words)} words")
    if missing_words:
        print(f"  Missing: {missing_words}")
    
    # Create ManifoldData object
    data = ManifoldData(
        embeddings=embeddings,
        words=found_words,
        category=category,
        embedding_model=embedding_model,
        missing_words=missing_words
    )
    
    print(f"\n{data.summary()}")
    
    return data


def visualize_embeddings_2d(data: ManifoldData, method: str = 'pca', save_path: Optional[str] = None):
    """
    Quick 2D visualization of embeddings.
    
    Args:
        data: ManifoldData object
        method: 'pca' or 'tsne'
        save_path: Optional path to save figure
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    
    print(f"\nCreating 2D visualization ({method.upper()})...")
    
    if method == 'pca':
        reducer = PCA(n_components=2)
        coords = reducer.fit_transform(data.embeddings)
        var_explained = reducer.explained_variance_ratio_
        title_extra = f" (var: {var_explained[0]:.1%}, {var_explained[1]:.1%})"
    else:
        reducer = TSNE(n_components=2, perplexity=min(30, len(data.words)-1), random_state=42)
        coords = reducer.fit_transform(data.embeddings)
        title_extra = ""
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    ax.scatter(coords[:, 0], coords[:, 1], s=100, alpha=0.7, c='steelblue', edgecolors='white')
    
    # Add word labels
    for i, word in enumerate(data.words):
        ax.annotate(word, (coords[i, 0], coords[i, 1]), 
                   fontsize=9, alpha=0.8,
                   xytext=(5, 5), textcoords='offset points')
    
    ax.set_title(f"{data.category} embeddings - {method.upper()}{title_extra}", fontsize=14)
    ax.set_xlabel(f"{method.upper()} 1")
    ax.set_ylabel(f"{method.upper()} 2")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()
    return coords


def plot_pca_variance(data: ManifoldData, save_path: Optional[str] = None):
    """Plot PCA cumulative variance explained."""
    from sklearn.decomposition import PCA
    
    pca = PCA()
    pca.fit(data.embeddings)
    
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Individual variance
    n_show = min(50, len(pca.explained_variance_ratio_))
    ax1.bar(range(1, n_show+1), pca.explained_variance_ratio_[:n_show], color='steelblue', alpha=0.7)
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Variance Explained')
    ax1.set_title('Variance per Component')
    ax1.set_xlim(0, n_show+1)
    
    # Cumulative variance
    ax2.plot(range(1, len(cumvar)+1), cumvar, 'b-', linewidth=2)
    ax2.axhline(0.90, color='r', linestyle='--', alpha=0.7, label='90%')
    ax2.axhline(0.95, color='g', linestyle='--', alpha=0.7, label='95%')
    ax2.axhline(0.99, color='orange', linestyle='--', alpha=0.7, label='99%')
    
    # Mark dimensions needed
    dim_90 = np.argmax(cumvar >= 0.90) + 1
    dim_95 = np.argmax(cumvar >= 0.95) + 1
    ax2.scatter([dim_90, dim_95], [0.90, 0.95], s=100, c=['red', 'green'], zorder=5)
    ax2.annotate(f'd={dim_90}', (dim_90, 0.90), xytext=(10, -10), textcoords='offset points')
    ax2.annotate(f'd={dim_95}', (dim_95, 0.95), xytext=(10, 10), textcoords='offset points')
    
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Variance Explained')
    ax2.set_title('Cumulative Variance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(f'{data.category} - PCA Analysis ({data.n_samples} samples, {data.embedding_dim}D)', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def main():
    """Main function demonstrating Phase 1 pipeline."""
    
    # Configuration
    DATA_DIR = "data"
    RESULTS_DIR = "results"
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    # First, let's see what categories are available
    print("Available categories in BLESS dataset:")
    print("-" * 40)
    loader = BLESSLoader(DATA_DIR)
    loader.download()
    print(loader.summary())
    
    # Choose a category for analysis
    # 'ground_mammal' has good variety, 'vehicle' is also good
    CATEGORY = "ground_mammal"
    
    # Prepare data
    data = prepare_manifold_data(
        category=CATEGORY,
        dataset="bless",
        embedding_model="semantic",  # Use semantic category embeddings
        include_relations=True,  # Include coordinate terms
        data_dir=DATA_DIR
    )
    
    # Save prepared data
    data.save(f"{RESULTS_DIR}/{CATEGORY}_embeddings.npz")
    
    # Compute and display statistics
    print("\n" + "="*50)
    print("Basic Statistics")
    print("="*50)
    stats = data.basic_statistics()
    print(f"  Norm: {stats['norm_mean']:.3f} ± {stats['norm_std']:.3f}")
    print(f"  Pairwise distance: {stats['distance_mean']:.3f} ± {stats['distance_std']:.3f}")
    print(f"  Cosine similarity: {stats['cosine_sim_mean']:.3f} ± {stats['cosine_sim_std']:.3f}")
    print(f"  PCA dims for 90% var: {stats['pca_dim_90']}")
    print(f"  PCA dims for 95% var: {stats['pca_dim_95']}")
    print(f"  PCA dims for 99% var: {stats['pca_dim_99']}")
    
    # Save statistics
    with open(f"{RESULTS_DIR}/{CATEGORY}_stats.json", 'w') as f:
        # Convert numpy types for JSON serialization
        stats_json = {k: v if not isinstance(v, np.ndarray) else v.tolist() for k, v in stats.items()}
        json.dump(stats_json, f, indent=2)
    
    # Visualizations
    print("\n" + "="*50)
    print("Generating visualizations...")
    print("="*50)
    
    visualize_embeddings_2d(data, method='pca', save_path=f"{RESULTS_DIR}/{CATEGORY}_pca_2d.png")
    plot_pca_variance(data, save_path=f"{RESULTS_DIR}/{CATEGORY}_pca_variance.png")
    
    print("\n" + "="*50)
    print("Phase 1 Complete!")
    print("="*50)
    print(f"\nOutputs saved to {RESULTS_DIR}/")
    print("  - {CATEGORY}_embeddings.npz: Prepared data")
    print("  - {CATEGORY}_stats.json: Basic statistics")
    print("  - {CATEGORY}_pca_2d.png: 2D visualization")
    print("  - {CATEGORY}_pca_variance.png: PCA analysis")
    
    return data


if __name__ == "__main__":
    data = main()
