import tensorflow as tf
from tensorflow.keras import layers, models, Input
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import numpy as np

def build_autoencoder(input_dim, encoding_dim=128):
    """
    Builds a simple autoencoder model.
    """
    input_layer = Input(shape=(input_dim,))
    
    # Encoder
    encoded = layers.Dense(512, activation='relu')(input_layer)
    encoded = layers.Dense(256, activation='relu')(encoded)
    encoded = layers.Dense(encoding_dim, activation='relu')(encoded)
    
    # Decoder
    decoded = layers.Dense(256, activation='relu')(encoded)
    decoded = layers.Dense(512, activation='relu')(decoded)
    decoded = layers.Dense(input_dim, activation='sigmoid')(decoded)
    
    autoencoder = models.Model(input_layer, decoded)
    encoder = models.Model(input_layer, encoded)
    
    autoencoder.compile(optimizer='adam', loss='binary_crossentropy')
    
    return autoencoder, encoder

def train_autoencoder(X, encoding_dim=128, epochs=50, batch_size=32):
    input_dim = X.shape[1]
    autoencoder, encoder = build_autoencoder(input_dim, encoding_dim)
    
    history = autoencoder.fit(X, X,
                              epochs=epochs,
                              batch_size=batch_size,
                              shuffle=True,
                              validation_split=0.2,
                              verbose=1)
    
    return autoencoder, encoder, history

def perform_clustering(X, n_clusters=18):
    """
    Performs K-Means clustering.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X)
    return clusters, kmeans

def perform_tsne(X, n_components=2):
    """
    Performs t-SNE for visualization.
    """
    tsne = TSNE(n_components=n_components, random_state=42)
    X_embedded = tsne.fit_transform(X)
    return X_embedded
