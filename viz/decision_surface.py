# Visualizing the plane which the model decides how to classify classes with

import torch
import pandas as pd
import plotly.graph_objects as go
from model.train import SimpleNN
from data.generate import generate_dataset

def decision_surface():
    """Visualizes the decision surface of the trained model using Plotly."""
    # Load our model
    model = SimpleNN()
    model.load_state_dict(torch.load("model/model.pth"))
    model.eval()

    # Range of points
    df = generate_dataset()
    x_range = torch.linspace(df["x"].min(), df["x"].max(), 50)
    y_range = torch.linspace(df["y"].min(), df["y"].max(), 50)
    z_range = torch.linspace(df["z"].min(), df["z"].max(), 50)

    # Creating grid of points
    xx, yy, zz = torch.meshgrid(x_range, y_range, z_range, indexing="ij")
    points = torch.stack([xx.ravel(), yy.ravel(), zz.ravel()], dim=1).float()
    batch_size = 10000
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(points), batch_size):
            batch = points[i:i+batch_size]
            out = model(batch)
            all_preds.append(out)

    # Testing the New Dataset
    preds = torch.cat(all_preds).squeeze()
    new_df = pd.DataFrame(points.numpy(), columns=["x", "y", "z"])
    new_df["pred"] = preds.numpy()

    # Creating the Isosurface with its different thresholds
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    traces = []
    for p in thresholds:
        traces.append(go.Isosurface(
            x=new_df["x"].values,
            y=new_df["y"].values,
            z=new_df["z"].values,
            value=new_df["pred"].values,
            isomin=p,
            isomax=p,
            surface_count=1,
            opacity=0.4,
            name=f"p={p}",
            visible=(p == 0.5)
        ))

    # Points
    traces.append(go.Scatter3d(
        x=df["x"], 
        y=df["y"], 
        z=df["z"],
        mode="markers",
        marker=dict(size=2, color=df["label"], colorscale="RdBu", opacity=1),
    ))

    # Slider Steps
    steps = []
    for i, p in enumerate(thresholds):
        visibility = [i == j for j in range(len(thresholds))] + [True]
        steps.append(dict(
            method="update",
            args=[{"visible": visibility}],
            label=str(p)
        ))

    sliders = [dict(
        active=2,
        steps=steps,
    )]

    # Final Figure
    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Decision Isosurface of our Trained Model",
        template="plotly_dark",
        sliders=sliders,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z"
        )
    )

    fig.write_html("outputs/decision_surface.html")
    fig.show()

if __name__ == "__main__":
    decision_surface()