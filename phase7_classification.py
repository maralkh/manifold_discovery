"""
Phase 7: Manifold-Based Classification

Maps new data points to existing category manifolds using:
1. Distance-based methods (centroid, k-NN, geodesic)
2. Projection-based methods (reconstruction error)
3. Density-based methods (local outlier factor)
4. Ensemble methods (combine multiple signals)

The goal is to answer: Given a new word, which category manifold does it belong to?
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import json
from scipy.spatial.distance import cdist
from scipy.stats import zscore
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EllipticEnvelope
from sklearn.svm import OneClassSVM
import warnings

import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from phase1_data_prep import ManifoldData
from src.embeddings import SemanticCategoryEmbedding


# =============================================================================
# Category Manifold Model
# =============================================================================

@dataclass
class ManifoldModel:
    """
    A learned model of a category's manifold structure.
    Used for classifying new points.
    """
    category: str
    n_samples: int
    ambient_dim: int
    
    # Core data
    embeddings: np.ndarray = field(default_factory=lambda: np.array([]))
    words: List[str] = field(default_factory=list)
    
    # Centroid and spread
    centroid: np.ndarray = field(default_factory=lambda: np.array([]))
    covariance: np.ndarray = field(default_factory=lambda: np.array([]))
    mean_radius: float = 0.0
    std_radius: float = 0.0
    
    # Local structure
    nn_model: Any = None  # NearestNeighbors model
    k_neighbors: int = 5
    
    # PCA model for projection
    pca: Any = None
    intrinsic_dim: int = 10
    
    # Density model
    lof_model: Any = None
    
    # Statistics for normalization
    mean_nn_distance: float = 0.0
    std_nn_distance: float = 0.0
    
    def fit(self, X: np.ndarray, words: List[str], intrinsic_dim: int = 10):
        """Fit the manifold model to data."""
        self.embeddings = X
        self.words = words
        self.n_samples, self.ambient_dim = X.shape
        self.intrinsic_dim = min(intrinsic_dim, self.n_samples - 1)
        
        # Centroid and spread
        self.centroid = np.mean(X, axis=0)
        centered = X - self.centroid
        self.covariance = np.cov(centered.T)
        
        radii = np.linalg.norm(centered, axis=1)
        self.mean_radius = np.mean(radii)
        self.std_radius = np.std(radii)
        
        # k-NN model
        self.k_neighbors = min(5, self.n_samples - 1)
        self.nn_model = NearestNeighbors(n_neighbors=self.k_neighbors)
        self.nn_model.fit(X)
        
        # Compute NN distance statistics
        distances, _ = self.nn_model.kneighbors(X)
        self.mean_nn_distance = np.mean(distances[:, -1])
        self.std_nn_distance = np.std(distances[:, -1])
        
        # PCA model
        self.pca = PCA(n_components=self.intrinsic_dim)
        self.pca.fit(X)
        
        # LOF model for density estimation
        if self.n_samples > 5:
            self.lof_model = LocalOutlierFactor(
                n_neighbors=min(5, self.n_samples - 1),
                novelty=True
            )
            self.lof_model.fit(X)
        
        return self
    
    def distance_to_centroid(self, x: np.ndarray) -> float:
        """Euclidean distance from point to manifold centroid."""
        return float(np.linalg.norm(x - self.centroid))
    
    def distance_to_nearest(self, x: np.ndarray) -> Tuple[float, str]:
        """Distance to nearest point on manifold."""
        distances, indices = self.nn_model.kneighbors(x.reshape(1, -1))
        nearest_idx = indices[0, 0]
        return float(distances[0, 0]), self.words[nearest_idx]
    
    def mean_knn_distance(self, x: np.ndarray) -> float:
        """Mean distance to k nearest neighbors."""
        distances, _ = self.nn_model.kneighbors(x.reshape(1, -1))
        return float(np.mean(distances))
    
    def projection_error(self, x: np.ndarray) -> float:
        """Reconstruction error when projecting onto manifold's PCA subspace."""
        projected = self.pca.transform(x.reshape(1, -1))
        reconstructed = self.pca.inverse_transform(projected)
        return float(np.linalg.norm(x - reconstructed.flatten()))
    
    def lof_score(self, x: np.ndarray) -> float:
        """Local Outlier Factor score (negative = more outlier-like)."""
        if self.lof_model is None:
            return 0.0
        return float(self.lof_model.score_samples(x.reshape(1, -1))[0])
    
    def mahalanobis_distance(self, x: np.ndarray) -> float:
        """Mahalanobis distance to manifold center."""
        try:
            centered = x - self.centroid
            # Regularized inverse
            cov_reg = self.covariance + 1e-6 * np.eye(self.ambient_dim)
            cov_inv = np.linalg.inv(cov_reg)
            return float(np.sqrt(centered @ cov_inv @ centered))
        except:
            return float(np.linalg.norm(x - self.centroid))
    
    def normalized_score(self, x: np.ndarray) -> float:
        """
        Compute normalized membership score (higher = better fit).
        Combines multiple signals.
        """
        # Distance-based (normalized by manifold scale)
        centroid_dist = self.distance_to_centroid(x)
        centroid_score = np.exp(-centroid_dist / (self.mean_radius + 1e-10))
        
        # k-NN distance (normalized)
        knn_dist = self.mean_knn_distance(x)
        knn_score = np.exp(-knn_dist / (self.mean_nn_distance + 1e-10))
        
        # Projection error (normalized)
        proj_error = self.projection_error(x)
        proj_score = np.exp(-proj_error / (self.mean_radius + 1e-10))
        
        # LOF score (already normalized, higher = more inlier-like)
        lof = self.lof_score(x)
        lof_score = 1.0 / (1.0 + np.exp(-lof))  # Sigmoid
        
        # Combine scores
        return 0.3 * centroid_score + 0.3 * knn_score + 0.2 * proj_score + 0.2 * lof_score
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize model parameters."""
        return {
            'category': self.category,
            'n_samples': self.n_samples,
            'ambient_dim': self.ambient_dim,
            'intrinsic_dim': self.intrinsic_dim,
            'mean_radius': float(self.mean_radius),
            'std_radius': float(self.std_radius),
            'mean_nn_distance': float(self.mean_nn_distance),
            'k_neighbors': self.k_neighbors
        }


# =============================================================================
# Manifold Classifier
# =============================================================================

@dataclass
class ClassificationResult:
    """Result of classifying a point."""
    query_word: str
    query_embedding: np.ndarray
    
    # Rankings
    rankings: List[Tuple[str, float]] = field(default_factory=list)
    
    # Detailed scores per category
    scores: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Best match
    predicted_category: str = ""
    confidence: float = 0.0
    
    # Nearest neighbors
    nearest_words: Dict[str, Tuple[str, float]] = field(default_factory=dict)
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            f"Classification Result for: '{self.query_word}'",
            "=" * 50,
            f"Predicted: {self.predicted_category} (confidence: {self.confidence:.3f})",
            "",
            "Top 5 Categories:",
        ]
        
        for i, (cat, score) in enumerate(self.rankings[:5]):
            nearest = self.nearest_words.get(cat, ("?", 0))
            lines.append(f"  {i+1}. {cat}: {score:.3f} (nearest: {nearest[0]})")
        
        return '\n'.join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query_word': self.query_word,
            'predicted_category': self.predicted_category,
            'confidence': float(self.confidence),
            'rankings': [(cat, float(score)) for cat, score in self.rankings],
            'nearest_words': {cat: (word, float(dist)) 
                            for cat, (word, dist) in self.nearest_words.items()}
        }


class ManifoldClassifier:
    """
    Classifier that maps new points to category manifolds.
    """
    
    def __init__(self):
        self.models: Dict[str, ManifoldModel] = {}
        self.embedding_model = None
        self.categories: List[str] = []
        self.is_fitted = False
    
    def fit(self, category_data: Dict[str, ManifoldData], 
            intrinsic_dim: int = 10,
            verbose: bool = True):
        """
        Fit manifold models for all categories.
        
        Args:
            category_data: Dictionary mapping category names to ManifoldData
            intrinsic_dim: Target intrinsic dimension for PCA
            verbose: Print progress
        """
        if verbose:
            print("Fitting manifold classifier...")
        
        for cat, data in category_data.items():
            if verbose:
                print(f"  Fitting {cat} ({data.embeddings.shape[0]} samples)...")
            
            model = ManifoldModel(
                category=cat,
                n_samples=data.embeddings.shape[0],
                ambient_dim=data.embeddings.shape[1]
            )
            model.fit(data.embeddings, data.words, intrinsic_dim)
            self.models[cat] = model
        
        self.categories = list(self.models.keys())
        self.embedding_model = SemanticCategoryEmbedding(dim=100)
        self.is_fitted = True
        
        if verbose:
            print(f"  Fitted {len(self.categories)} category models")
        
        return self
    
    def get_embedding(self, word: str, category_hint: str = None) -> np.ndarray:
        """Get embedding for a word."""
        return self.embedding_model.get_embedding(word, category=category_hint)
    
    def classify(self, x: np.ndarray, 
                word: str = "unknown",
                method: str = "ensemble") -> ClassificationResult:
        """
        Classify a point to the best-matching category manifold.
        
        Args:
            x: Embedding vector
            word: Word string (for reporting)
            method: Classification method
                - "centroid": Distance to centroid
                - "knn": k-nearest neighbor distance
                - "projection": Reconstruction error
                - "lof": Local outlier factor
                - "ensemble": Combine all methods
        
        Returns:
            ClassificationResult with rankings and scores
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")
        
        result = ClassificationResult(
            query_word=word,
            query_embedding=x
        )
        
        # Compute scores for each category
        category_scores = {}
        
        for cat, model in self.models.items():
            scores = {}
            
            # Distance-based scores (lower distance = higher score)
            centroid_dist = model.distance_to_centroid(x)
            scores['centroid_dist'] = centroid_dist
            scores['centroid_score'] = np.exp(-centroid_dist / (model.mean_radius + 1e-10))
            
            # k-NN
            nn_dist, nearest_word = model.distance_to_nearest(x)
            result.nearest_words[cat] = (nearest_word, nn_dist)
            scores['nn_dist'] = nn_dist
            scores['knn_score'] = np.exp(-model.mean_knn_distance(x) / (model.mean_nn_distance + 1e-10))
            
            # Projection
            proj_error = model.projection_error(x)
            scores['proj_error'] = proj_error
            scores['proj_score'] = np.exp(-proj_error / (model.mean_radius + 1e-10))
            
            # LOF
            lof = model.lof_score(x)
            scores['lof'] = lof
            scores['lof_score'] = 1.0 / (1.0 + np.exp(-lof))
            
            # Combined score
            if method == "centroid":
                scores['final_score'] = scores['centroid_score']
            elif method == "knn":
                scores['final_score'] = scores['knn_score']
            elif method == "projection":
                scores['final_score'] = scores['proj_score']
            elif method == "lof":
                scores['final_score'] = scores['lof_score']
            else:  # ensemble
                scores['final_score'] = model.normalized_score(x)
            
            result.scores[cat] = scores
            category_scores[cat] = scores['final_score']
        
        # Rank categories
        result.rankings = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Best prediction
        result.predicted_category = result.rankings[0][0]
        
        # Confidence: margin between top 2
        if len(result.rankings) >= 2:
            top_score = result.rankings[0][1]
            second_score = result.rankings[1][1]
            result.confidence = top_score - second_score
        else:
            result.confidence = result.rankings[0][1]
        
        return result
    
    def classify_word(self, word: str, 
                     category_hint: str = None,
                     method: str = "ensemble") -> ClassificationResult:
        """Classify a word by first computing its embedding."""
        embedding = self.get_embedding(word, category_hint)
        return self.classify(embedding, word, method)
    
    def batch_classify(self, words: List[str],
                      method: str = "ensemble",
                      verbose: bool = True) -> List[ClassificationResult]:
        """Classify multiple words."""
        results = []
        for i, word in enumerate(words):
            if verbose and (i + 1) % 10 == 0:
                print(f"  Classified {i+1}/{len(words)} words...")
            results.append(self.classify_word(word, method=method))
        return results
    
    def evaluate(self, test_data: Dict[str, ManifoldData],
                method: str = "ensemble",
                verbose: bool = True) -> Dict[str, Any]:
        """
        Evaluate classifier on held-out test data.
        
        Returns accuracy and confusion matrix.
        """
        correct = 0
        total = 0
        predictions = []
        actuals = []
        
        for true_cat, data in test_data.items():
            for i, word in enumerate(data.words):
                embedding = data.embeddings[i]
                result = self.classify(embedding, word, method)
                
                predictions.append(result.predicted_category)
                actuals.append(true_cat)
                
                if result.predicted_category == true_cat:
                    correct += 1
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        # Build confusion matrix
        categories = self.categories
        confusion = np.zeros((len(categories), len(categories)), dtype=int)
        cat_to_idx = {cat: i for i, cat in enumerate(categories)}
        
        for pred, actual in zip(predictions, actuals):
            if pred in cat_to_idx and actual in cat_to_idx:
                confusion[cat_to_idx[actual], cat_to_idx[pred]] += 1
        
        if verbose:
            print(f"\nEvaluation Results:")
            print(f"  Accuracy: {accuracy:.3f} ({correct}/{total})")
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'confusion_matrix': confusion,
            'categories': categories,
            'predictions': predictions,
            'actuals': actuals
        }
    
    def save(self, path: str):
        """Save classifier to file."""
        data = {
            'categories': self.categories,
            'models': {cat: model.to_dict() for cat, model in self.models.items()}
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def explain_classification(self, result: ClassificationResult) -> str:
        """Generate explanation for classification result."""
        top_cat = result.predicted_category
        top_scores = result.scores[top_cat]
        nearest = result.nearest_words[top_cat]
        
        explanation = [
            f"\nWhy '{result.query_word}' → {top_cat}?",
            "=" * 50,
            f"",
            f"1. NEAREST NEIGHBOR:",
            f"   Closest word in {top_cat}: '{nearest[0]}' (dist: {nearest[1]:.3f})",
            f"",
            f"2. DISTANCE TO CATEGORY CENTER:",
            f"   Distance: {top_scores['centroid_dist']:.3f}",
            f"   Score: {top_scores['centroid_score']:.3f}",
            f"",
            f"3. FIT TO LOCAL STRUCTURE:",
            f"   k-NN score: {top_scores['knn_score']:.3f}",
            f"   LOF score: {top_scores['lof_score']:.3f}",
            f"",
            f"4. PROJECTION FIT:",
            f"   Reconstruction error: {top_scores['proj_error']:.3f}",
            f"   Projection score: {top_scores['proj_score']:.3f}",
            f"",
            f"5. COMPARISON WITH RUNNER-UP:",
        ]
        
        if len(result.rankings) >= 2:
            second_cat = result.rankings[1][0]
            second_scores = result.scores[second_cat]
            explanation.extend([
                f"   {second_cat}: {result.rankings[1][1]:.3f}",
                f"   Margin: {result.confidence:.3f}",
            ])
        
        return '\n'.join(explanation)


# =============================================================================
# Cross-Validation
# =============================================================================

def leave_one_out_cv(category_data: Dict[str, ManifoldData],
                    method: str = "ensemble",
                    verbose: bool = True) -> Dict[str, Any]:
    """
    Perform leave-one-out cross-validation.
    
    For each word, train on all others and predict that word.
    """
    if verbose:
        print("Running leave-one-out cross-validation...")
    
    results = []
    
    for test_cat, test_data in category_data.items():
        if verbose:
            print(f"\n  Testing {test_cat}...")
        
        for test_idx in range(len(test_data.words)):
            # Create training data (exclude test point)
            train_data = {}
            
            for cat, data in category_data.items():
                if cat == test_cat:
                    # Exclude test point
                    mask = np.ones(len(data.words), dtype=bool)
                    mask[test_idx] = False
                    train_words = [w for i, w in enumerate(data.words) if mask[i]]
                    train_emb = data.embeddings[mask]
                    
                    if len(train_words) > 2:
                        train_data[cat] = ManifoldData(
                            category=cat,
                            embedding_model=data.embedding_model,
                            words=train_words,
                            embeddings=train_emb
                        )
                else:
                    train_data[cat] = data
            
            # Train classifier
            clf = ManifoldClassifier()
            clf.fit(train_data, verbose=False)
            
            # Test
            test_word = test_data.words[test_idx]
            test_emb = test_data.embeddings[test_idx]
            
            result = clf.classify(test_emb, test_word, method)
            
            results.append({
                'word': test_word,
                'true_category': test_cat,
                'predicted_category': result.predicted_category,
                'correct': result.predicted_category == test_cat,
                'confidence': result.confidence,
                'top_5': [cat for cat, _ in result.rankings[:5]]
            })
    
    # Compute metrics
    accuracy = np.mean([r['correct'] for r in results])
    top5_accuracy = np.mean([r['true_category'] in r['top_5'] for r in results])
    
    if verbose:
        print(f"\nLOO-CV Results:")
        print(f"  Top-1 Accuracy: {accuracy:.3f}")
        print(f"  Top-5 Accuracy: {top5_accuracy:.3f}")
    
    return {
        'accuracy': accuracy,
        'top5_accuracy': top5_accuracy,
        'results': results
    }


# =============================================================================
# Visualization
# =============================================================================

def plot_classification_result(result: ClassificationResult,
                              top_k: int = 8,
                              save_path: Optional[str] = None):
    """Visualize classification scores."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Score bar chart
    ax1 = axes[0]
    top_rankings = result.rankings[:top_k]
    categories = [r[0] for r in top_rankings]
    scores = [r[1] for r in top_rankings]
    
    colors = ['green' if cat == result.predicted_category else 'steelblue' 
              for cat in categories]
    
    bars = ax1.barh(range(len(categories)), scores, color=colors, 
                   edgecolor='black', alpha=0.7)
    ax1.set_yticks(range(len(categories)))
    ax1.set_yticklabels(categories)
    ax1.set_xlabel('Score')
    ax1.set_title(f"Classification: '{result.query_word}'")
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3, axis='x')
    
    # Add score labels
    for bar, score in zip(bars, scores):
        ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontsize=9)
    
    # 2. Component scores for top category
    ax2 = axes[1]
    top_cat = result.predicted_category
    top_scores = result.scores[top_cat]
    
    components = ['centroid_score', 'knn_score', 'proj_score', 'lof_score']
    labels = ['Centroid', 'k-NN', 'Projection', 'LOF']
    values = [top_scores[c] for c in components]
    
    ax2.bar(labels, values, color='darkorange', edgecolor='black', alpha=0.7)
    ax2.set_ylabel('Score')
    ax2.set_title(f"Score Components for '{top_cat}'")
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f"Manifold Classification: '{result.query_word}' → {result.predicted_category}",
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix(eval_result: Dict[str, Any],
                         save_path: Optional[str] = None):
    """Plot confusion matrix from evaluation."""
    confusion = eval_result['confusion_matrix']
    categories = eval_result['categories']
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Normalize by row (actual class)
    row_sums = confusion.sum(axis=1, keepdims=True)
    normalized = confusion / (row_sums + 1e-10)
    
    im = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    
    ax.set_xticks(range(len(categories)))
    ax.set_yticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(categories, fontsize=8)
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f"Confusion Matrix (Accuracy: {eval_result['accuracy']:.3f})")
    
    plt.colorbar(im, ax=ax, label='Proportion')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()


def plot_method_comparison(category_data: Dict[str, ManifoldData],
                          save_path: Optional[str] = None):
    """Compare different classification methods."""
    methods = ['centroid', 'knn', 'projection', 'lof', 'ensemble']
    
    # Train one classifier
    clf = ManifoldClassifier()
    clf.fit(category_data, verbose=False)
    
    # Evaluate each method
    results = {}
    for method in methods:
        eval_result = clf.evaluate(category_data, method=method, verbose=False)
        results[method] = eval_result['accuracy']
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))
    bars = ax.bar(methods, [results[m] for m in methods], color=colors,
                  edgecolor='black', alpha=0.7)
    
    ax.set_ylabel('Accuracy')
    ax.set_title('Classification Method Comparison')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, method in zip(bars, methods):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{results[method]:.3f}', ha='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    
    plt.show()
    
    return results


# =============================================================================
# Interactive Demo
# =============================================================================

def interactive_classify(clf: ManifoldClassifier, 
                        words: List[str],
                        verbose: bool = True) -> List[ClassificationResult]:
    """
    Interactively classify a list of words and show results.
    """
    results = []
    
    for word in words:
        result = clf.classify_word(word)
        results.append(result)
        
        if verbose:
            print(f"\n{result.summary()}")
    
    return results


# =============================================================================
# Main
# =============================================================================

def main():
    """Main function for Phase 7."""
    
    # Configuration
    RESULTS_DIR = "results"
    
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    
    print("=" * 60)
    print("PHASE 7: MANIFOLD-BASED CLASSIFICATION")
    print("=" * 60)
    
    # Load all category data
    from src.data_loader import BLESSLoader
    loader = BLESSLoader("data")
    all_categories = [cat for cat, count in loader.list_categories() if count >= 10]
    
    print(f"\nLoading {len(all_categories)} categories...")
    
    category_data = {}
    for cat in all_categories:
        data_path = f"{RESULTS_DIR}/{cat}_embeddings.npz"
        if Path(data_path).exists():
            category_data[cat] = ManifoldData.load(data_path)
        else:
            print(f"  Warning: No data for {cat}, skipping...")
    
    print(f"Loaded {len(category_data)} categories")
    
    # Train classifier
    print("\n" + "=" * 60)
    print("TRAINING MANIFOLD CLASSIFIER")
    print("=" * 60)
    
    clf = ManifoldClassifier()
    clf.fit(category_data, intrinsic_dim=10, verbose=True)
    
    # Evaluate on training data (gives upper bound)
    print("\n" + "=" * 60)
    print("EVALUATION (Training Data)")
    print("=" * 60)
    
    eval_result = clf.evaluate(category_data, method="ensemble", verbose=True)
    
    # Compare methods (just compute accuracy, skip visualization for speed)
    print("\n" + "=" * 60)
    print("METHOD COMPARISON")
    print("=" * 60)
    
    methods = ['centroid', 'knn', 'projection', 'lof', 'ensemble']
    method_results = {}
    
    for method in methods:
        eval_res = clf.evaluate(category_data, method=method, verbose=False)
        method_results[method] = eval_res['accuracy']
        print(f"  {method}: {eval_res['accuracy']:.3f}")
    
    # Save comparison plot
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))
    bars = ax.bar(methods, [method_results[m] for m in methods], color=colors,
                  edgecolor='black', alpha=0.7)
    ax.set_ylabel('Accuracy')
    ax.set_title('Classification Method Comparison')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    for bar, method in zip(bars, methods):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{method_results[method]:.3f}', ha='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/classification_methods.png", dpi=150, bbox_inches='tight')
    print(f"  Saved to {RESULTS_DIR}/classification_methods.png")
    
    # Test on novel words
    print("\n" + "=" * 60)
    print("TESTING NOVEL WORDS")
    print("=" * 60)
    
    test_words = [
        # Animals
        "hamster", "parrot", "salmon", "spider", "lizard",
        # Artifacts
        "hammer", "chair", "shirt", "car", "piano",
        # Plants
        "oak", "carrot", "apple",
        # Ambiguous
        "bat", "mouse", "bass"
    ]
    
    print("\nClassifying test words:")
    for word in test_words:
        result = clf.classify_word(word)
        nearest = result.nearest_words[result.predicted_category]
        print(f"  {word:15} → {result.predicted_category:20} "
              f"(conf: {result.confidence:.3f}, nearest: {nearest[0]})")
    
    # Detailed example
    print("\n" + "=" * 60)
    print("DETAILED EXAMPLE")
    print("=" * 60)
    
    example_word = "penguin"
    result = clf.classify_word(example_word)
    print(result.summary())
    print(clf.explain_classification(result))
    
    plot_classification_result(
        result,
        save_path=f"{RESULTS_DIR}/classification_example.png"
    )
    
    # Plot confusion matrix
    plot_confusion_matrix(
        eval_result,
        save_path=f"{RESULTS_DIR}/confusion_matrix.png"
    )
    
    # Save classifier info
    clf.save(f"{RESULTS_DIR}/manifold_classifier.json")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    print(f"""
    Manifold-Based Classification Results:
    
    1. TRAINING:
       - {len(category_data)} category manifolds learned
       - Each model captures: centroid, k-NN structure, PCA subspace, LOF
    
    2. ACCURACY (on training data):
       - Ensemble method: {eval_result['accuracy']:.3f}
       - Best single method: {max(method_results.items(), key=lambda x: x[1])}
    
    3. CLASSIFICATION APPROACH:
       - Combines 4 signals: centroid distance, k-NN, projection error, LOF
       - Ensemble weighting: 30% centroid, 30% kNN, 20% projection, 20% LOF
    
    4. KEY INSIGHT:
       - New words can be mapped to category manifolds using learned geometry
       - Multiple geometric signals provide robust classification
       - Nearest neighbor provides interpretable explanation
    
    5. APPLICATIONS:
       - Word sense disambiguation
       - Ontology extension
       - Semantic similarity
       - Zero-shot classification (with pretrained embeddings)
    """)
    
    print("\n" + "=" * 60)
    print("PHASE 7 COMPLETE!")
    print("=" * 60)
    
    return clf, eval_result


if __name__ == "__main__":
    clf, eval_result = main()
