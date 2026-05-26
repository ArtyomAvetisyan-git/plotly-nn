# Loss Landscape Visualization

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from model.train import SimpleNN
from data.generate import generate_dataset

def loss_landscape():
    """Visualizes the loss landscape around the trained model's weights using Plotly."""
    # Load our model
    model = SimpleNN()
    model.load_state_dict(torch.load("model/model.pth"))
    model.eval()

    # Creating 2 random direction vectors
    parameters = torch.cat([p.data.flatten() for p in model.parameters()])
    n = len(parameters)

    vector1 = np.random.randn(n)
    vector2 = np.random.randn(n)

    # Normalizing the vectors
    vector1 = vector1 / np.linalg.norm(vector1)
    vector2 = vector2 / np.linalg.norm(vector2)

    # Making coefficient grid
    alpha = np.linspace(-1, 1, 40)
    beta = np.linspace(-1, 1, 40)
    alpha_grid, beta_grid = np.meshgrid(alpha, beta)

    # Loading our data
    df = generate_dataset()
    X = df[["x", "y", "z"]].values
    y = df["label"].values
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train = torch.tensor(X_train).float()
    y_train = torch.tensor(y_train).float().unsqueeze(1)

    # Loading our weights
    weights = torch.cat([p.data.flatten() for p in model.parameters()])
    criterion = nn.BCELoss()

    # Loss Matrix
    loss_matrix = np.zeros((40, 40))

    # Computing loss for alpha beta
    for i in range(40):
        for j in range(40):
            new_weights = weights + alpha_grid[i, j] * torch.tensor(vector1) + beta_grid[i, j] * torch.tensor(vector2)
            idx = 0
            for p in model.parameters():
                num_elements = p.numel()
                p.data = new_weights[idx:idx+num_elements].reshape(p.data.shape).float()
                idx += num_elements

            with torch.no_grad():
                out = model(X_train)
                loss = criterion(out, y_train)
                loss_matrix[i][j] = loss.item()
                
    # Actual Loss at (0, 0)
    actual_loss = loss_matrix[20][20]

    # Plot
    fig = go.Figure()

    fig.add_trace(go.Surface(
        x=alpha_grid,
        y=beta_grid,
        z=loss_matrix,
        contours=dict(
            z=dict(show=True, project=dict(z=True))
        ),
        name="Loss Landscape"
    ))

    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[actual_loss],
        mode="markers",
        marker=dict(size=6, color="red"),
        name="Trained Model"
    ))

    fig.update_layout(
        title="Loss Landscape",
        template="plotly_dark",
        scene=dict(
            xaxis_title="Alpha",
            yaxis_title="Beta",
            zaxis_title="Loss"
        )
    )

    fig.write_html("outputs/loss_landscape.html")
    fig.show()

if __name__ == "__main__":
    loss_landscape()