from data.generate import generate_dataset
from model.train import train
from viz.scatter3d import scatter3d
from viz.training_curves import training_curves
from viz.decision_surface import decision_surface
from viz.loss_landscape import loss_landscape


def full_pipeline():
    print("Generating dataset...")
    generate_dataset()

    print("Training model...")
    train()

    print("Creating 3D scatter plot...")
    scatter3d()

    print("Creating training curves...")
    training_curves()

    print("Creating decision surface...")
    decision_surface()

    print("Creating loss landscape...")
    loss_landscape()

    print("Pipeline completed!")


if __name__ == "__main__":
    full_pipeline()