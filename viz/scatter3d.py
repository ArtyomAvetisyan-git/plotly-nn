# Generating a 3D scatter plot using Plotly to visualize the datasets of small and large spheres.

import plotly.graph_objects as go
from data.generate import generate_dataset

def scatter3d():
    """Generates a 3D scatter plot for the small and large spheres dataset."""
    df = generate_dataset()

    # Dataset Seperation for Classes 0 and 1
    df_0 = df[df["label"]==0]
    df_1 = df[df["label"]==1]

    # Scatter3d for Class 0
    scatter0 = go.Scatter3d(
        x=df_0["x"], 
        y=df_0["y"], 
        z=df_0["z"],
        mode="markers",
        name="Class 0 (Small Spheres)",
        marker=dict(size=4, opacity=0.7, color="blue")
    )

    # Scatter3d for Class 1
    scatter1 = go.Scatter3d(
        x=df_1["x"], 
        y=df_1["y"], 
        z=df_1["z"],
        mode="markers",
        name="Class 1 (Large Spheres)",
        marker=dict(size=4, opacity=0.7, color="red")
    )

    # Initializing the figure and adding both scatter plots
    fig = go.Figure(data=[scatter0, scatter1])

    # Updating layout to match project requirements
    fig.update_layout(
        title="3D Sphere Plots",
        template="plotly_dark",
        updatemenus=[
            dict(
                type="buttons",
                buttons=[
                    dict(label="Both Classes", method="update", args=[{"visible": [True, True]}]),
                    dict(label="Class 0", method="update", args=[{"visible": [True, False]}]),
                    dict(label="Class 1", method="update", args=[{"visible": [False, True]}]),]
            )
        ]
    )

    fig.show()

if __name__ == "__main__":
    scatter3d()
    