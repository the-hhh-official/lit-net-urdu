# LitNetUrdu

**Graph-based Analysis of Authorial Style in Urdu Literature**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph%20Analysis-blue)
![Domain](https://img.shields.io/badge/Domain-Urdu%20Literature-green)

## Overview

LitNetUrdu is a computational literary analysis research project that investigates authorial style in Urdu fiction through character networks. Instead of relying exclusively on vocabulary or linguistic patterns, the project examines how authors organize characters, relationships, and narrative structures.

Each literary work is represented as a graph, where characters form the nodes and their co-occurrences form the edges. Social Network Analysis (SNA), Machine Learning, and Graph Neural Networks are used to explore whether these structural patterns can serve as distinctive fingerprints of an author's writing style.

## Research Objectives

- Construct character co-occurrence networks from Urdu literary works.
- Investigate structural differences between authors' narrative styles.
- Extract meaningful graph-level and character-level features.
- Explore graph representation learning for author classification.
- Identify similarities and differences between literary works through clustering.
- Contribute to computational literary analysis in Urdu.

## Dataset

The repository contains metadata for **52 literary works from seven Urdu authors**.

| Author | Literary Works |
| --- | ---: |
| Abdullah Hussain | 7 |
| Ashfaq Ahmed | 6 |
| Bano Qudsia | 9 |
| Intizar Hussain | 6 |
| Munshi Premchand | 8 |
| Mustansar Hussain Tarar | 10 |
| Mirza Hadi Ruswa | 6 |
| **Total** | **52** |

The dataset includes:

- Digitized Urdu literary texts
- Character alias mappings
- Character attributes
- Character co-occurrence networks
- Network edge lists
- Book-level metadata
- Learned graph embeddings

## Methodology

```mermaid
flowchart TD
    A[Urdu Literary Texts] --> B[OCR and Text Preprocessing]
    B --> C[Character Identification and Alias Mapping]
    C --> D[Character Co-occurrence Graphs]
    D --> E[Structural and Node Features]
    E --> F[Traditional Machine Learning]
    D --> G[Graph2Vec]
    D --> H[Graph Attention Network]
    E --> H
    G --> I[Authorial Style Analysis]
    F --> I
    H --> J[Book-level Embeddings]
    J --> I
    J --> K[Autoencoder Augmentation and Classification]
    K --> I
```

### 1. Text Digitization and Preprocessing

Urdu text is extracted from PDF documents using Optical Character Recognition (OCR) and organized into page-indexed DOCX files.

Character alias dictionaries are used to map alternative names and titles to consistent character identities.

### 2. Character Network Construction

Each literary work is represented as an undirected, weighted graph.

- **Nodes:** Characters appearing in a literary work.
- **Edges:** Co-occurrence between characters.
- **Edge weights:** Frequency of character co-occurrence.
- **Node attributes:** Gender, narrative role, and title or class, where available.

Character networks are constructed using different page windows:

| Window | Description |
| --- | --- |
| W0 | Same-page co-occurrence |
| W5 | Co-occurrence within a five-page window |
| W10 | Co-occurrence within a ten-page window |

Co-occurrence serves as a proxy for narrative association rather than a verified direct interaction.

### 3. Social Network Analysis (SNA)

Structural properties of character networks are extracted to investigate differences in narrative organization.

These include:

- Number of nodes and edges
- Graph density
- Degree distribution
- Edge weights
- Centrality measures
- Character-level attributes

### 4. Machine Learning

Traditional machine learning algorithms are used to explore author classification based on extracted network features.

The implemented approaches include:

- Logistic Regression
- Random Forest
- K-Means Clustering

### 5. Graph2Vec

Graph2Vec is used to generate fixed-length vector representations of literary graphs.

These embeddings capture structural information about character networks and provide inputs for downstream machine learning tasks.

### 6. Graph Attention Networks (GAT)

Graph Attention Networks are employed to learn representations of literary character networks while incorporating character-level attributes.

Graph-level pooling produces book-level embeddings representing the structural characteristics of individual literary works.

### 7. Autoencoder-Based Augmentation

Autoencoders are explored for augmenting learned graph embeddings and supporting downstream author classification experiments.

### 8. Clustering and Visualization

K-Means clustering and UMAP visualization are used to explore similarities between literary works and investigate potential author-specific structural patterns.

## Technologies Used

| Technology | Purpose |
| --- | --- |
| Python | Core implementation |
| NetworkX | Graph construction and network analysis |
| PyTorch | Deep learning |
| PyTorch Geometric | Graph neural networks |
| Scikit-learn | Machine learning and clustering |
| Karate Club | Graph2Vec embeddings |
| NumPy | Numerical computations |
| Pandas | Dataset processing |
| UMAP | Dimensionality reduction |
| Matplotlib | Visualization |
| Playwright | OCR workflow automation |
| python-docx | Document processing |

## Repository Structure

```text
lit-net-urdu/
|
|-- JSONs/                     # Character alias data
|-- NodeFeatures/              # Character-level attributes
|-- SNA_CSVs&NodeFeatures/      # Character networks and features
|-- splitted_docx_books/        # Digitized document segments
|-- splitted_pdf_books/         # PDF document segments
|
|-- OCRAuto.py                 # Urdu OCR automation
|-- TXTConverter.py            # Text-to-DOCX conversion
|-- grapher.py                 # Character graph construction
|
|-- P1.py                      # Structural feature classification
|-- P2.py                      # Character attribute classification
|-- P3.py                      # Graph2Vec experiments
|-- GAT.py                     # Graph Attention Network experiments
|-- ML_on_GAT_embeddings.py     # Embedding augmentation and classification
|-- Cluster.py                 # Clustering and visualization
|
|-- books_metadata - w0.csv    # Same-page graph metadata
|-- books_metadata - w5.csv    # Windowed graph metadata
|-- features_metadata.csv      # Node feature metadata
|-- gat_fingerprints.csv       # Learned book-level embeddings
|-- gat_fingerprints.npy       # NumPy representation of embeddings
|
|-- Authorial_Style_Urdu_Novels_Graphs_Paper_Draft.pdf
|-- README.md
```

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/the-hhh-official/lit-net-urdu.git
cd lit-net-urdu
```

### Dependencies

The project requires Python and the relevant libraries listed in the Technologies Used section.

PyTorch Geometric and Karate Club may require version-specific installation steps.

Some scripts contain machine-specific Windows paths. Update these paths according to your local dataset location before executing the experiments.

### Run Graph Attention Network Experiments

```bash
python GAT.py
```

### Run Embedding-Based Classification

```bash
python ML_on_GAT_embeddings.py
```

### Run Clustering Experiments

```bash
python Cluster.py
```

The repository is organized as a collection of research experiments rather than a single end-to-end application.

## Research Significance

Urdu remains comparatively underrepresented in computational literary research and natural language processing.

LitNetUrdu explores an alternative approach to literary analysis by representing literary works through character networks rather than relying exclusively on conventional linguistic features.

The project brings together several research domains:

- Computational Literary Analysis
- Digital Humanities
- Social Network Analysis
- Graph Representation Learning
- Graph Neural Networks
- Authorship Analysis
- Urdu Language Computing

## Research Paper

The research paper draft is available in the repository:

[Authorial Style in Urdu Novels — Research Paper Draft](Authorial_Style_Urdu_Novels_Graphs_Paper_Draft.pdf)

## Contributors

Developed collaboratively as an academic research project.

## Future Work

- Expand the dataset to include additional Urdu authors and literary works.
- Improve automated character identification and alias resolution.
- Explore additional graph neural network architectures.
- Investigate chapter-level and temporal character networks.
- Compare graph-based representations with conventional text-based authorship analysis.
- Improve experimental reproducibility.

## Data Usage

The original literary works belong to their respective authors and rights holders. Access and reuse of source texts are subject to applicable copyright and permissions.

---

**LitNetUrdu — Exploring Urdu Literature through Graphs and Machine Learning.**
