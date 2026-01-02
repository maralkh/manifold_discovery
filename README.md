# Manifold Discovery for Word Embeddings

Explore the geometric structure of semantic similarity in word embedding spaces.

## Project Overview

This project investigates what manifold structure underlies word embeddings when restricted to semantic categories. Rather than assuming embeddings live in flat Euclidean space, we probe for intrinsic dimensionality, topological features, and geometric properties.

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Semantic       │ ──▶ │  Word            │ ──▶ │  Manifold       │
│  Categories     │     │  Embeddings      │     │  Analysis       │
│  (BLESS)        │     │  (100D)          │     │                 │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

## Project Structure

```
manifold_discovery/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── phase1_data_prep.py       # Phase 1: Data loading and embedding
├── phase2_intrinsic_dim.py   # Phase 2: Intrinsic dimensionality estimation
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # BLESS dataset loader
│   └── embeddings.py         # Word embedding generators
├── data/                     # Downloaded/cached data
├── results/                  # Output files and visualizations
└── notebooks/                # Jupyter notebooks (optional)
```

## Phases

| Phase | Goal | Status |
|-------|------|--------|
| **Phase 1** | Data & Embeddings | ✅ Complete |
| **Phase 2** | Intrinsic Dimensionality | ✅ Complete |
| **Phase 3** | Topological Analysis | ✅ Complete |
| **Phase 4** | Manifold Learning | ✅ Complete |
| **Phase 5** | Geometric Characterization | ⏳ Planned |

## Quick Start

### Installation

```bash
# Clone or download the project
cd manifold_discovery

# Install dependencies
pip install -r requirements.txt
```

### Run Phase 1: Data Preparation

```bash
python phase1_data_prep.py
```

**What it does:**
- Loads BLESS semantic category dataset (463 words, 17 categories)
- Generates semantic embeddings (100D)
- Computes basic statistics
- Creates PCA visualizations

**Outputs:**
- `results/{category}_embeddings.npz` — Prepared embedding data
- `results/{category}_stats.json` — Basic statistics
- `results/{category}_pca_2d.png` — 2D PCA visualization
- `results/{category}_pca_variance.png` — PCA variance analysis

### Run Phase 2: Intrinsic Dimensionality

```bash
python phase2_intrinsic_dim.py
```

**What it does:**
- Estimates intrinsic dimension using multiple methods:
  - Maximum Likelihood Estimation (MLE / Levina-Bickel)
  - Local PCA
  - Correlation Dimension
  - Two-NN estimator
- Analyzes dimension at multiple scales
- Compares estimates across methods

**Outputs:**
- `results/{category}_intrinsic_dim.json` — Dimension estimates
- `results/{category}_dimension_analysis.png` — Multi-scale analysis plot

### Run Phase 3: Topological Analysis

```bash
python phase3_topology.py
```

**What it does:**
- Computes persistent homology using Ripser
- Calculates Betti numbers (connected components, loops, voids)
- Generates persistence diagrams and barcodes
- Identifies topologically significant features

**Outputs:**
- `results/{category}_topology.json` — Topological analysis results
- `results/{category}_topology_summary.png` — Comprehensive topology visualization
- `results/{category}_barcodes.png` — Persistence barcodes

### Run Phase 4: Manifold Learning

```bash
python phase4_manifold_learning.py
```

**What it does:**
- Applies 6 manifold learning algorithms:
  - UMAP, t-SNE, Isomap, LLE, Spectral Embedding, MDS
- Computes quality metrics for each method:
  - Trustworthiness, Continuity, Neighborhood Preservation, Distance Correlation
- Ranks methods and identifies best embedding
- Generates comparison visualizations

**Outputs:**
- `results/{category}_manifold.json` — Metrics and rankings
- `results/{category}_manifold_embeddings.npz` — All 2D embeddings
- `results/{category}_manifold_summary.png` — Comprehensive comparison
- `results/{category}_best_embedding.png` — Best method visualization

## Dataset: BLESS

The BLESS (Baroni-Lenci Evaluation of Semantic Spaces) dataset contains concrete nouns organized into 17 semantic categories:

| Category | Examples | Count |
|----------|----------|-------|
| ground_mammal | dog, cat, elephant, lion | 37 |
| bird | eagle, sparrow, penguin | 32 |
| vehicle | car, airplane, boat | 20 |
| fruit | apple, banana, orange | 29 |
| tool | hammer, screwdriver, saw | 30 |
| ... | ... | ... |

Total: **463 concept words**

## Embedding Model

Since external pretrained embeddings require network access, this project uses **Semantic Category Embeddings** — a deterministic embedding scheme that:

1. Assigns each category a random subspace (30D)
2. Adds semantic feature vectors shared across related categories (20D)
3. Includes word-specific variation via character n-grams (50D)

This creates embeddings where:
- Words from the same category cluster together
- Related categories (e.g., all animals) share structure
- Individual words remain distinguishable

## Configuration

Edit the constants in each phase script to customize:

```python
# In phase1_data_prep.py or phase2_intrinsic_dim.py

CATEGORY = "ground_mammal"  # Which category to analyze
DATA_DIR = "data"           # Data storage directory
RESULTS_DIR = "results"     # Output directory
```

### Available Categories

```python
from src.data_loader import BLESSLoader
loader = BLESSLoader()
print(loader.summary())
```

## API Reference

### Data Loading

```python
from src.data_loader import BLESSLoader

loader = BLESSLoader("data")
words = loader.get_category_words("ground_mammal")
# ['bear', 'buffalo', 'cat', 'dog', ...]

# Include coordinate relations for richer vocabulary
words_extended = loader.get_all_words_with_relations("ground_mammal")
```

### Embeddings

```python
from src.embeddings import SemanticCategoryEmbedding

emb = SemanticCategoryEmbedding(dim=100)
vectors, found, missing = emb.get_embeddings(words)
# vectors: (n_words, 100) numpy array
```

### ManifoldData Container

```python
from phase1_data_prep import ManifoldData

# Load prepared data
data = ManifoldData.load("results/ground_mammal_embeddings.npz")
print(data.summary())
print(data.basic_statistics())
```

## Extending the Project

### Adding New Datasets

Implement a loader in `src/data_loader.py`:

```python
class MyDatasetLoader:
    def get_category_words(self, category: str) -> List[str]:
        ...
    
    def list_categories(self) -> List[Tuple[str, int]]:
        ...
```

### Using Pretrained Embeddings

If you have network access, modify `src/embeddings.py`:

```python
from src.embeddings import CompactEmbeddingLoader

# Uses gensim to download GloVe
loader = CompactEmbeddingLoader("glove-wiki-gigaword-100")
```

## Mathematical Background

### Intrinsic Dimensionality

The **intrinsic dimension** of a dataset is the minimum number of parameters needed to describe it. For data on a manifold embedded in high-dimensional space:

- **Ambient dimension**: The dimension of the embedding space (e.g., 100D)
- **Intrinsic dimension**: The dimension of the underlying manifold (e.g., ~30D)

### Estimation Methods

1. **MLE (Levina-Bickel)**: Uses the rate of growth of k-nearest neighbor distances
2. **Local PCA**: Counts significant eigenvalues in local neighborhoods
3. **Correlation Dimension**: Measures how point counts scale with radius
4. **Two-NN**: Uses ratio of distances to nearest and second-nearest neighbors

### Persistent Homology

Persistent homology tracks topological features (components, loops, voids) across scales:

- **Betti numbers** (β₀, β₁, β₂): Count features at a given scale
  - β₀: Connected components
  - β₁: Loops/tunnels (1-dimensional holes)
  - β₂: Voids/cavities (2-dimensional holes)
  
- **Persistence diagrams**: Plot birth vs. death times of features
  - Points far from diagonal = significant features
  - Points near diagonal = noise

- **Barcodes**: Visualize feature lifetimes as horizontal bars

### Manifold Learning Algorithms

Each algorithm makes different assumptions about the data structure:

| Algorithm | Preserves | Best For |
|-----------|-----------|----------|
| **UMAP** | Local + Global | General purpose, fast |
| **t-SNE** | Local neighborhoods | Cluster visualization |
| **Isomap** | Geodesic distances | Smooth manifolds |
| **LLE** | Local linearity | Unrolling manifolds |
| **Spectral** | Graph structure | Community detection |
| **MDS** | Pairwise distances | Global structure |

Quality metrics:
- **Trustworthiness**: Are low-D neighbors true neighbors in high-D?
- **Continuity**: Are high-D neighbors preserved in low-D?
- **Neighborhood Preservation**: Fraction of k-NN preserved
- **Distance Correlation**: Global distance preservation

## References

- Levina & Bickel (2004). Maximum Likelihood Estimation of Intrinsic Dimension
- Facco et al. (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information
- Baroni & Lenci (2011). How we BLESSed distributional semantic evaluation

## License

MIT License
