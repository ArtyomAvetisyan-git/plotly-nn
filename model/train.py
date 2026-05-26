# Creating a simple Neural Network, training it, and saving its parameters and training history.

import torch
import torch.nn as nn
import json
from sklearn.model_selection import train_test_split
from data.generate import generate_dataset

class SimpleNN(nn.Module):
    def __init__(self, input_size=3, hidden_size=16):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

def accuracy(outputs, labels):
    """Calculates Accuracy given outputs and ground truth labels."""
    preds = (outputs >= 0.5).float()
    return (preds == labels).float().mean()

def train():
    """Trains the SimpleNN on the generated dataset and saves the model and training history."""
    df = generate_dataset()
    X = torch.tensor(df[["x", "y", "z"]].values)
    y = torch.tensor(df["label"].values).unsqueeze(1)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)
    X_train, y_train = X_train.float(), y_train.float()
    X_val, y_val = X_val.float(), y_val.float()

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    model = SimpleNN()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(150):
        model.train()
        out = model(X_train)
        loss = criterion(out, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_acc = accuracy(out, y_train)

        model.eval()
        with torch.no_grad():
            val_out = model(X_val)
            val_loss = criterion(val_out, y_val)
            val_acc = accuracy(val_out, y_val)

        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss.item())
        history["train_acc"].append(train_acc.item())
        history["val_acc"].append(val_acc.item())

        if (epoch+1) % 10 == 0:
            print(
                f"epoch: {epoch+1}: "
                f"training loss: {loss.item():.4f}, val loss: {val_loss.item():.4f}, "
                f"training accuracy: {train_acc.item():.4f}, val accuracy: {val_acc.item():.4f}"
            )

    with open("model/history.json", "w") as f:
        json.dump(history, f)
    torch.save(model.state_dict(), "model/model.pth")

if __name__ == "__main__":
    train()