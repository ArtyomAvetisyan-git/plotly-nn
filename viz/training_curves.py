# Loss and Accuracy curves visualization with Plotly

import json
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def training_curves():
    """Visualizes the training and validation loss and accuracy curves using Plotly."""
    with open("model/history.json", "r") as f:
        history = json.load(f)

    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    train_acc = history["train_acc"]
    val_acc = history["val_acc"]

    epochs = list(range(1, len(train_loss)+1))
    best_epoch = val_loss.index(min(val_loss))+1

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Loss", "Accuracy"],
    )

    # Loss
    fig.add_trace(go.Scatter(x=epochs, y=train_loss, name="Train Loss"), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=val_loss, name="Val Loss"), row=1, col=1)

    # Accuracy
    fig.add_trace(go.Scatter(x=epochs, y=train_acc, name="Train Acc"), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=val_acc, name="Val Acc"), row=1, col=2)

    # Best Epoch
    for col in [1, 2]:
        fig.add_vline(
            x=best_epoch,
            line=dict(color="white", dash="dash", width=1.5),
            row=1, col=col
        )

    # Annotation for Best Epoch
    fig.add_annotation(
        x=best_epoch,
        y=max(train_loss),
        text=f"Best Epoch - {best_epoch}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="white",
        font=dict(color="white"),
        xref="x", yref="y"
    )

    # Range Sliders
    fig.update_layout(
        title=dict(text="Training Curves", font=dict(size=20)),
        template="plotly_dark",
        legend=dict(orientation="h",xanchor="center",yanchor="top",x=0.5,y=1.25),
        xaxis=dict(title="Epoch", rangeslider=dict(visible=True)),
        xaxis2=dict(title="Epoch", rangeslider=dict(visible=True)),
        yaxis=dict(title="Loss"),
        yaxis2=dict(title="Accuracy"),
    )

    fig.write_html("outputs/training_curves.html")
    fig.show()

if __name__ == "__main__":
    training_curves()