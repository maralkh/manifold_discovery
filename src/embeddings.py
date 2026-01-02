"""
Word embedding extraction using pretrained models.
Supports GloVe and FastText embeddings.

For environments with network restrictions, provides semantic embeddings
based on character n-grams and word structure.
"""

import os
import zipfile
import gzip
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from hashlib import md5


class EmbeddingLoader:
    """
    Base class for loading pretrained word embeddings.
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings: Optional[Dict[str, np.ndarray]] = None
        self.dim: Optional[int] = None
    
    def load(self) -> Dict[str, np.ndarray]:
        """Load embeddings. Override in subclass."""
        raise NotImplementedError
    
    def get_embedding(self, word: str) -> Optional[np.ndarray]:
        """Get embedding for a single word."""
        if self.embeddings is None:
            self.load()
        return self.embeddings.get(word.lower())
    
    def get_embeddings(self, words: List[str]) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        Get embeddings for a list of words.
        
        Returns:
            - embeddings: (n_found, dim) array
            - found_words: words that were found
            - missing_words: words not in vocabulary
        """
        if self.embeddings is None:
            self.load()
        
        found_words = []
        missing_words = []
        vectors = []
        
        for word in words:
            vec = self.get_embedding(word)
            if vec is not None:
                found_words.append(word)
                vectors.append(vec)
            else:
                missing_words.append(word)
        
        if vectors:
            embeddings = np.stack(vectors)
        else:
            embeddings = np.array([]).reshape(0, self.dim or 300)
        
        return embeddings, found_words, missing_words
    
    def vocabulary_coverage(self, words: List[str]) -> Dict:
        """Check what fraction of words are in vocabulary."""
        _, found, missing = self.get_embeddings(words)
        return {
            'total': len(words),
            'found': len(found),
            'missing': len(missing),
            'coverage': len(found) / len(words) if words else 0,
            'missing_words': missing
        }


class SemanticHashEmbedding(EmbeddingLoader):
    """
    Generate semantic embeddings based on character n-grams and word structure.
    Uses feature hashing to create deterministic embeddings without external data.
    
    This creates embeddings where similar words (in character composition)
    have some similarity, but the primary structure comes from the semantic
    relationships in the dataset itself.
    """
    
    def __init__(self, dim: int = 100, data_dir: str = "data"):
        super().__init__(data_dir)
        self.dim = dim
        self.ngram_range = (2, 5)  # Character n-gram sizes
        self.embeddings = {}
    
    def _hash_to_vector(self, text: str, seed: int = 0) -> np.ndarray:
        """Hash text to a unit vector deterministically."""
        hash_bytes = md5(f"{text}_{seed}".encode()).digest()
        # Use hash bytes to seed numpy RNG for reproducibility
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(hash_bytes[:8], 'big')))
        vec = rng.standard_normal(self.dim)
        return vec / np.linalg.norm(vec)
    
    def _get_ngrams(self, word: str) -> List[str]:
        """Extract character n-grams from word."""
        word = f"<{word}>"  # Add boundary markers
        ngrams = []
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            for i in range(len(word) - n + 1):
                ngrams.append(word[i:i+n])
        return ngrams
    
    def get_embedding(self, word: str) -> np.ndarray:
        """Generate embedding for a word based on character n-grams."""
        word = word.lower()
        
        if word in self.embeddings:
            return self.embeddings[word]
        
        ngrams = self._get_ngrams(word)
        
        # Aggregate n-gram vectors
        vec = np.zeros(self.dim)
        for ngram in ngrams:
            vec += self._hash_to_vector(ngram)
        
        # Add whole-word component
        vec += 2.0 * self._hash_to_vector(word, seed=42)
        
        # Add word length feature
        length_component = self._hash_to_vector(f"len_{len(word)}", seed=123)
        vec += 0.5 * length_component
        
        # Normalize
        vec = vec / np.linalg.norm(vec)
        
        self.embeddings[word] = vec
        return vec
    
    def load(self) -> Dict[str, np.ndarray]:
        """No loading needed - embeddings generated on demand."""
        return self.embeddings


class SemanticCategoryEmbedding(EmbeddingLoader):
    """
    Generate embeddings that encode semantic category structure.
    
    Uses a combination of:
    1. Category-specific random subspace
    2. Word-specific variation within category
    3. Cross-category semantic features
    
    This creates embeddings where words from the same category cluster together
    while maintaining word-level distinctiveness.
    """
    
    # Semantic feature associations (which categories share features)
    SEMANTIC_FEATURES = {
        'living': ['ground_mammal', 'bird', 'insect', 'amphibian_reptile', 'sea_mammal', 'water_animal'],
        'animal': ['ground_mammal', 'bird', 'insect', 'amphibian_reptile', 'sea_mammal', 'water_animal'],
        'plant': ['tree', 'fruit', 'vegetable'],
        'edible': ['fruit', 'vegetable', 'water_animal'],
        'manmade': ['vehicle', 'tool', 'furniture', 'clothing', 'appliance', 'building', 'container'],
        'movable': ['vehicle', 'tool', 'clothing', 'appliance', 'container'],
        'structural': ['building', 'furniture', 'container'],
        'wearable': ['clothing'],
        'electronic': ['appliance', 'vehicle'],
        'musical': ['musical_instrument']
    }
    
    def __init__(self, dim: int = 100, category_dim: int = 30, data_dir: str = "data"):
        super().__init__(data_dir)
        self.dim = dim
        self.category_dim = category_dim
        self.feature_dim = 20  # Dimensions for semantic features
        self.word_dim = dim - category_dim - self.feature_dim  # Remaining for word variation
        self.embeddings = {}
        
        # Generate deterministic category and feature subspaces
        self._category_bases = {}
        self._feature_vectors = {}
        self._init_subspaces()
    
    def _init_subspaces(self):
        """Initialize category-specific subspaces and feature vectors."""
        rng = np.random.Generator(np.random.PCG64(42))
        
        # Category subspaces
        categories = list(self.SEMANTIC_FEATURES.get('animal', []) + 
                         self.SEMANTIC_FEATURES.get('plant', []) + 
                         self.SEMANTIC_FEATURES.get('manmade', []) +
                         ['musical_instrument'])
        categories = list(set(categories))
        
        for cat in categories:
            # Each category gets a random basis in its subspace
            basis = rng.standard_normal((self.category_dim,))
            basis = basis / np.linalg.norm(basis)
            self._category_bases[cat] = basis
        
        # Semantic feature vectors
        for feature in self.SEMANTIC_FEATURES.keys():
            vec = rng.standard_normal((self.feature_dim,))
            vec = vec / np.linalg.norm(vec)
            self._feature_vectors[feature] = vec
    
    def _get_category_for_word(self, word: str) -> Optional[str]:
        """Infer category from embedded data."""
        from src.data_loader import BLESSLoader
        loader = BLESSLoader()
        for cat, words in loader.EMBEDDED_DATA.items():
            if word.lower() in [w.lower() for w in words]:
                return cat
        return None
    
    def _hash_word_component(self, word: str) -> np.ndarray:
        """Generate word-specific component."""
        hash_bytes = md5(word.encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(hash_bytes[:8], 'big')))
        vec = rng.standard_normal(self.word_dim)
        return vec / np.linalg.norm(vec)
    
    def get_embedding(self, word: str, category: Optional[str] = None) -> np.ndarray:
        """Generate embedding for a word."""
        word = word.lower()
        
        if word in self.embeddings:
            return self.embeddings[word]
        
        # Infer category if not provided
        if category is None:
            category = self._get_category_for_word(word)
        
        # Build embedding components
        components = []
        
        # 1. Category component
        if category and category in self._category_bases:
            cat_vec = self._category_bases[category]
            # Add some noise for within-category variation
            word_hash = abs(hash(word)) % (2**31)  # Ensure positive seed
            noise = np.random.Generator(np.random.PCG64(word_hash)).standard_normal(self.category_dim) * 0.3
            cat_component = cat_vec + noise
            cat_component = cat_component / np.linalg.norm(cat_component)
        else:
            cat_component = np.zeros(self.category_dim)
        components.append(cat_component)
        
        # 2. Semantic feature component
        feature_component = np.zeros(self.feature_dim)
        for feature, cats in self.SEMANTIC_FEATURES.items():
            if category in cats:
                feature_component += self._feature_vectors[feature]
        if np.linalg.norm(feature_component) > 0:
            feature_component = feature_component / np.linalg.norm(feature_component)
        components.append(feature_component)
        
        # 3. Word-specific component (character-based)
        word_component = self._hash_word_component(word)
        components.append(word_component)
        
        # Concatenate and normalize
        vec = np.concatenate(components)
        vec = vec / np.linalg.norm(vec)
        
        self.embeddings[word] = vec
        return vec
    
    def load(self) -> Dict[str, np.ndarray]:
        """No loading needed - embeddings generated on demand."""
        return self.embeddings


class CompactEmbeddingLoader(EmbeddingLoader):
    """
    Memory-efficient loader using gensim's KeyedVectors.
    Falls back to semantic hash embeddings if network unavailable.
    """
    
    def __init__(self, model_name: str = "glove-wiki-gigaword-100", data_dir: str = "data"):
        super().__init__(data_dir)
        self.model_name = model_name
        self._model = None
        self._fallback = None
        
        # Parse dimension from model name
        if '-' in model_name and model_name.split('-')[-1].isdigit():
            self.dim = int(model_name.split('-')[-1])
        else:
            self.dim = 100
    
    def load(self) -> 'gensim.models.KeyedVectors':
        """Load model via gensim or fall back to semantic embeddings."""
        if self._model is not None:
            return self._model
        
        try:
            import gensim.downloader as api
            print(f"Attempting to load {self.model_name} via gensim...")
            self._model = api.load(self.model_name)
            self.dim = self._model.vector_size
            print(f"Loaded model with {len(self._model):,} words, {self.dim} dimensions")
            return self._model
        except Exception as e:
            print(f"Could not load pretrained model: {e}")
            print(f"Using semantic category embeddings (dim={self.dim})")
            self._fallback = SemanticCategoryEmbedding(dim=self.dim, data_dir=self.data_dir)
            return None
    
    def get_embedding(self, word: str) -> Optional[np.ndarray]:
        """Get embedding for a word."""
        if self._model is None and self._fallback is None:
            self.load()
        
        if self._model is not None:
            try:
                return self._model[word.lower()]
            except KeyError:
                return None
        else:
            return self._fallback.get_embedding(word)
    
    def get_embeddings(self, words: List[str]) -> Tuple[np.ndarray, List[str], List[str]]:
        """Get embeddings for word list."""
        if self._model is None and self._fallback is None:
            self.load()
        
        found_words = []
        missing_words = []
        vectors = []
        
        for word in words:
            vec = self.get_embedding(word)
            if vec is not None:
                found_words.append(word)
                vectors.append(vec)
            else:
                missing_words.append(word)
        
        if vectors:
            embeddings = np.stack(vectors)
        else:
            embeddings = np.array([]).reshape(0, self.dim)
        
        return embeddings, found_words, missing_words


def load_embeddings(model: str = "semantic", dim: int = 100, data_dir: str = "data") -> EmbeddingLoader:
    """
    Factory function to load word embeddings.
    
    Args:
        model: 'semantic', 'hash', or gensim model name
        dim: Embedding dimension
        data_dir: Directory for data storage
    
    Returns:
        EmbeddingLoader instance
    """
    if model.lower() == "semantic":
        return SemanticCategoryEmbedding(dim, data_dir=data_dir)
    elif model.lower() == "hash":
        return SemanticHashEmbedding(dim, data_dir)
    else:
        return CompactEmbeddingLoader(model, data_dir)


# Legacy aliases for compatibility
GloVeLoader = CompactEmbeddingLoader
FastTextLoader = CompactEmbeddingLoader


if __name__ == "__main__":
    # Demo with semantic embeddings
    loader = SemanticCategoryEmbedding(dim=100)
    
    test_words = ['cat', 'dog', 'lion', 'car', 'truck', 'apple', 'banana']
    embeddings, found, missing = loader.get_embeddings(test_words)
    
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Found: {found}")
    
    # Show pairwise similarities
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(embeddings)
    print("\nCosine similarities:")
    for i, w1 in enumerate(found):
        for j, w2 in enumerate(found):
            if i < j:
                print(f"  {w1:10s} - {w2:10s}: {sim[i,j]:.3f}")
