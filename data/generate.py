# Creating a function to generate a 3D classification dataset of two spheres.

import pandas as pd
import numpy as np

def generate_dataset(n_samples: int = 1500, noise: float = 0.3, random_state: int = 42) -> pd.DataFrame:
    """Generate a 3D binary classification dataset.
    The dataset is a dataset of two spheres and consists of two classes:
    -Class 0: points sampled from a small sphere
    -Class 1: points sampled from a larger sphere
    Both classes have noise added to the radius"""

    rng = np.random.RandomState(random_state)
    
    n0 = n_samples // 2
    n1 = n_samples - n0
    
    # Class 0: small sphere
    phi0 = rng.uniform(0, 2 * np.pi, n0)
    theta0 = rng.uniform(0, np.pi, n0)
    r0 = 1+rng.normal(0, noise, n0)
    x0 = r0 * np.sin(theta0) * np.cos(phi0)
    y0 = r0 * np.sin(theta0) * np.sin(phi0)
    z0 = r0 * np.cos(theta0)
    
    # Class 1: large sphere
    phi1 = rng.uniform(0, 2 * np.pi, n1)
    theta1 = rng.uniform(0, np.pi, n1)
    r1 = 3+rng.normal(0, noise, n1)
    x1 = r1 * np.sin(theta1) * np.cos(phi1)
    y1 = r1 * np.sin(theta1) * np.sin(phi1)
    z1 = r1 * np.cos(theta1)
    
    # Full dataset
    df = pd.DataFrame({
        "x": np.concatenate([x0, x1]),
        "y": np.concatenate([y0, y1]),
        "z": np.concatenate([z0, z1]),
        "label": [0] * n0 + [1] * n1
    })
    
    return df

# Checking shape
if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/dataset.csv", index=False)
    print(df.head())
    print(f"Shape: {df.shape}")