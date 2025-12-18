import pandas as pd
import os

def load_data(filepath=None):
    """
    Loads the dataset. If filepath is not provided, downloads the Delaney dataset.
    """
    if filepath and os.path.exists(filepath):
        return pd.read_csv(filepath)
    
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
    print(f"Downloading dataset from {url}...")
    df = pd.read_csv(url)
    
    # Save to data directory if it exists
    save_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'delaney_processed.csv')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Dataset saved to {save_path}")
    
    return df

if __name__ == "__main__":
    load_data()
