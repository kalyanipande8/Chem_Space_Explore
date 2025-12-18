# Chemical Space Exploration with Unsupervised Learning

This project explores the chemical space of over 1,000 molecules using unsupervised learning techniques. It utilizes TensorFlow for autoencoder-based dimensionality reduction, t-SNE for visualization, and K-Means for clustering.

## Project Structure

- `data/`: Contains the dataset (Delaney/ESOL).
- `src/`: Source code for data loading, feature generation, and modeling.
  - `data_loader.py`: Downloads and loads the dataset.
  - `features.py`: Generates Morgan fingerprints from SMILES.
  - `models.py`: Contains the TensorFlow Autoencoder, K-Means clustering, and t-SNE implementation.
- `notebooks/`: Jupyter notebooks for analysis.
  - `analysis.ipynb`: Main analysis notebook demonstrating the workflow.
- `requirements.txt`: List of dependencies.

## Setup

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the analysis notebook:
    ```bash
    jupyter notebook notebooks/analysis.ipynb
    ```

## Methodology

1.  **Data Loading**: The Delaney (ESOL) dataset is used as a proxy for biomolecular data.
2.  **Feature Extraction**: Morgan fingerprints (radius 2, 2048 bits) are generated using RDKit.
3.  **Dimensionality Reduction**: A TensorFlow-based Autoencoder compresses the high-dimensional fingerprints into a lower-dimensional latent space.
4.  **Clustering**: K-Means clustering is performed on the latent representations to identify 18 distinct chemical clusters.
5.  **Visualization**: t-SNE is used to visualize the chemical space, colored by cluster assignment.

## Results

The project identifies 18 chemical clusters, which can be analyzed for lead optimization and structure-activity relationship (SAR) studies. The t-SNE plot provides a visual map of the chemical space.
