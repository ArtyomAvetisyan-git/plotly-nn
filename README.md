# Neural Network Visualizer

An advanced machine learning visualization project built with Python, PyTorch, and Plotly.

This project generates a synthetic 3D dataset, trains a neural network classifier, and visualizes both the learning process and the model’s behavior using interactive 3D plots.

---

## Features

* Generate a custom 3D non-linear dataset
* Train a neural network using PyTorch
* Track training and validation performance
* Interactive 3D dataset visualization
* 3D decision boundary visualization
* Neural network loss landscape visualization
* One-command pipeline execution with `main.py`

---

## Project Structure

```bash
.
├── data/
│   ├── dataset.csv
│   └── generate.py
│
├── images/
│   ├── screenshot1.png
│   ├── screenshot2.png
│   └── screenshot3.png
│
├── model/
│   ├── history.json
│   ├── model.pth
│   └── train.py
│
├── outputs/
│
├── viz/
│   ├── decision_surface.py
│   ├── loss_landscape.py
│   ├── scatter3d.py
│   └── training_curves.py
│
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

---

## Project Preview

### Dataset Visualization

![Dataset Visualization](images/screenshot1.png)

---

### Training & Decision Surface

![Training Visualization](images/screenshot2.png)

---

### Loss Landscape

![Loss Landscape](images/screenshot3.png)

---

## Running The Project

Run the full pipeline:

```bash
python main.py
```

This runs the full pipeline and generates all visualizations automatically.

---

## Outputs

### 3D Scatter Plot

Interactive visualization of the generated dataset.

### Training Curves

Training and validation metrics across epochs.

### Decision Surface

3D neural network decision boundary visualization.

### Loss Landscape

Visualization of the loss surface around trained model weights.

---

## Technologies Used

* Python
* PyTorch
* Plotly
* NumPy
* Pandas
* Scikit-learn

---

## Requirements

```txt
numpy>=1.24
pandas>=2.0
plotly>=5.18
scikit-learn>=1.3
torch>=2.0
```

---

## Notes

* The `outputs/` folder is excluded from GitHub using `.gitignore`
* Model weights are stored in `model/model.pth`
* Training history is stored in `model/history.json`
* Interactive visualizations are exported as HTML files

---

## Author

Made by Artyom.

---
