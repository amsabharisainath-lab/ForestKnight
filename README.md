# 🌲 ForestKnight

### Multimodal AI for Bioacoustic Intelligence and Biodiversity Discovery

ForestKnight is an experimental multimodal biodiversity discovery platform designed to analyse environmental audio and images, identify known wildlife species, and investigate potentially unfamiliar biological patterns.

The project combines bioacoustic classification, deep-learning embeddings, computer vision, similarity search, and unsupervised discovery techniques.

---

## 🎯 Project Objectives

- Identify multiple animal species from environmental audio.
- Analyse recordings containing overlapping biological sounds.
- Extract meaningful acoustic embeddings.
- Detect patterns that do not confidently match known species.
- Cluster unfamiliar biological patterns for further investigation.
- Analyse wildlife images using multimodal vision models.
- Provide interpretable predictions with uncertainty awareness.

**Important:** An unfamiliar model prediction is not proof of a new species. All potential discoveries require further validation.

---

## 🧠 Technology Stack

### Audio Intelligence

| Model / Technology | Purpose |
|---|---|
| Perch 2.0 | Wildlife classification and acoustic embeddings |
| YAMNet | General environmental sound classification |
| Bird MixIT | Overlapping bird-call analysis |
| Librosa | Audio processing |
| SoundFile | Audio loading and writing |
| TensorFlow | Model inference |

### Vision Intelligence

| Model | Purpose |
|---|---|
| MegaDetector | Animal detection |
| BioCLIP 2 | Biological image classification |
| DINOv2 | Visual feature extraction |

### Discovery Engine

- k-Nearest Neighbours (kNN)
- Cosine similarity
- HDBSCAN clustering
- UMAP visualization
- Unknown-pattern registry
- Late multimodal fusion

### Development Environment

- Python
- PyTorch
- TensorFlow
- NumPy
- Pandas
- SciPy
- Scikit-learn

---

## 🏗️ Architecture

```text
                 FORESTKNIGHT
                       |
          +------------+------------+
          |                         |
     AUDIO INPUT               IMAGE INPUT
          |                         |
     AudioLoader             Image Preprocessing
          |                         |
     YAMNet / Perch          MegaDetector
          |                         |
   Audio Embeddings            BioCLIP 2
          |                         |
   Species Predictions         DINOv2
          |                         |
          +------------+------------+
                       |
                 FEATURE FUSION
                       |
              DISCOVERY ENGINE
                       |
          +------------+------------+
          |            |             |
        Known       Unknown       Ambiguous
       Species      Patterns       Results
          |            |             |
          +------------+-------------+
                       |
                EXPLANATION LAYER
```

---

## 📁 Project Structure

```text
ForestKnight/
│
├── ai-engine/
│   ├── audio/
│   │   ├── preprocessing/
│   │   ├── yamnet/
│   │   ├── perch/
│   │   └── inference/
│   │
│   ├── vision/
│   │   ├── preprocessing/
│   │   ├── megadetector/
│   │   ├── bioclip/
│   │   └── dinov2/
│   │
│   ├── discovery/
│   │   ├── knn/
│   │   ├── clustering/
│   │   ├── unknown_registry/
│   │   └── thresholds/
│   │
│   ├── fusion/
│   ├── evaluation/
│   ├── shared/
│   └── tests/
│
├── datasets/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── README.md
└── .gitignore
```

---

## 🔬 Current Development Progress

### Completed

- [x] Audio loading and preprocessing.
- [x] Mono conversion and sample-rate handling.
- [x] Five-second audio window generation.
- [x] YAMNet integration.
- [x] Perch 2.0 CPU integration.
- [x] Audio embedding extraction.
- [x] Window-level species prediction.
- [x] Batch processing of BirdCLEF recordings.
- [x] Prediction and embedding serialization.
- [x] YAMNet and Perch output comparison.
- [x] Initial cosine similarity analysis of Perch embeddings.

### In Progress

- [ ] Cross-recording embedding analysis.
- [ ] Unknown biological pattern detection.
- [ ] kNN-based similarity search.
- [ ] HDBSCAN clustering.
- [ ] Persistent unknown-pattern identification.
- [ ] Bird MixIT integration.
- [ ] Image intelligence integration.
- [ ] Multimodal late fusion.
- [ ] Ecological validation.
- [ ] Comprehensive model evaluation.

---

## 📊 Initial Experiments

Initial experiments use three BirdCLEF 2024 recordings:

- Asian Koel (*Eudynamys scolopaceus*)
- Yellow-billed Babbler (*Argya affinis*)
- Yellow-browed Bulbul (*Iole indica*)

Perch 2.0 generated 1,536-dimensional embeddings for 48 five-second audio windows.

Initial cosine similarity analysis showed differences between within-recording and cross-recording embeddings.

These experiments are exploratory and do not establish species-level generalization or validated unknown-species detection.

---

## 🧪 Evaluation Strategy

ForestKnight aims to evaluate:

- Precision
- Recall
- F1-score
- Mean Average Precision
- False positives per hour
- Unknown-pattern detection performance
- Noise rejection performance
- Cross-site and cross-recording generalization

Evaluation will use independent recording sessions and held-out species wherever possible to reduce data leakage.

---

## 💻 Development Environment

Current development environment:

- Ubuntu 24.04 through WSL2
- Python 3.12
- TensorFlow
- PyTorch
- NVIDIA RTX 5060 Laptop GPU
- 32 GB RAM

---

## ⚠️ Project Status

ForestKnight is currently under active development.

The existing results represent early engineering and exploratory experiments, not a validated biodiversity monitoring system.

Model predictions and similarity scores must not be interpreted as calibrated probabilities or confirmed biological discoveries.

---

## 📜 Data and Model Licensing

Datasets and pretrained models are not included in this repository.

Please obtain datasets and model weights from their official sources and follow their respective licensing, attribution, and usage requirements.

BirdCLEF and Xeno-canto recordings may carry individual licensing restrictions.

---

## 🌱 Vision

Build an AI-assisted biodiversity intelligence platform capable of identifying known wildlife, discovering unfamiliar acoustic patterns, and connecting audio and visual evidence to support ecological research.

**ForestKnight — Listen. Discover. Understand.**