# Fake account and review detection using graph neural networks (Capstone Project)

This is the repository for my Capstone Project. This project demonstrates an advanced machine learning pipeline for detecting malicious bots on Twitter. By leveraging the **TwiBot-20** dataset, the project explores the complex interplay between user descriptions, tweet text, metadata, and the underlying directed graph structure of social networks.

## Dataset Notice

This project makes use of the **TwiBot-20** dataset. Since the dataset is restricted from direct public distribution in this repository, you can download it from the following link:
[TwiBot-20 Dataset Download (Google Drive)](https://drive.google.com/drive/folders/1YY_fFK-ZS0lFDvoLaijoCp0yQ1CnG33i?usp=drive_link)

*Note: Within the drive, the `TwiBot-20-Format22.zip` archive is used. The codebase is designed flexibly so that it can be further utilized for the larger TwiBot-22 dataset.*

## Project Architecture

The repository is structured into two main phases: **Data Engineering** and **Analysis & Modeling**.

### 1. Data Engineering (`dataEngineering.zip`)
This directory contains the Python scripts responsible for parsing and extracting rich computational features from raw Twitter data:
- `preprocess.py`: Cleans and formats raw dataset files.
- `x_desc_sbert.py` & `x_text_sbert.py`: Generates dense textual embeddings for user descriptions and tweets using Sentence-BERT (SBERT).
- `x_gdv.py` & `x_graph.py`: Extracts structural graph features, such as Graphlet Degree Vectors (GDV) and node centrality metrics, mapping out the network behavior of bots vs. humans.
- `x_meta.py`: Processes tabular metadata (e.g., account age, follower/following counts).

### 2. Analysis & Modeling (`notebook.zip`)
A sequential exploration, training, and evaluation pipeline mapping out the narrative of the capstone:
- **`1_EDA.ipynb`**: Exploratory data analysis for semantic topic modeling on tweets and profile descriptions.
- **`2_CommunityAnalysis.ipynb`**: Deep dive into the sparse, directed structure of the graph. Features insight-oriented network plots (like degree and centrality distributions) alongside explicit statistical logs and saved CSV artifacts.
- **`3_Model.ipynb`**: The core graph-based machine learning architecture (integrating GNNs and NLP features) trained to classify accounts.
- **`4_Results.ipynb`**: Comprehensive evaluation of model performance, summarizing post-build text outputs, final metrics, and feature importance.

## Getting Started

To run this project locally, ensure you have a Python environment mapped to the dependencies:

1. **Install Dependencies:**
   The project relies on PyTorch (with PyTorch Geometric), HuggingFace Transformers, NetworkX, and other data science libraries.
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare the Data:**
   Download the dataset from the provided Google Drive link, place it in the project root (or as expected by the scripts), and run the feature engineering scripts in `dataEngineering.zip` to generate the `.pt` and `.csv` files.

3. **Run the Notebooks:**
   Launch Jupyter and follow the numerical order of the notebooks in `notebook.zip` to reproduce the analytical results.

## About this Capstone
This project is built to demonstrate end-to-end data pipeline construction, merging natural language processing (NLP) with graph properties to uncover bot networks. A strong emphasis is placed on **reproducibility**—meaning every visual insight is backed by full statistical artifacts—simplifying the process of interpreting structural metrics in social networks.

