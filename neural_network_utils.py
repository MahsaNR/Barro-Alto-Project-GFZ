"""Neural network functions for notebooks 9 and 10."""

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from modelling_utils import NAMES, TARGETS, get_spectra


def prepare(samples):
    """Select the spectra, scale the targets and split into training and test data."""
    X = get_spectra(samples).loc[:, "401.0":"2450.0"].values
    y = samples[TARGETS].values
    y = (y - y.min(axis=0)) / (y.max(axis=0) - y.min(axis=0))
    parts = train_test_split(X, y, test_size=0.2, random_state=42)
    return [torch.tensor(part, dtype=torch.float32) for part in parts]


def build_network(sizes):
    """Fully connected network with ReLU between the layers."""
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
    return nn.Sequential(*layers[:-1])  # no ReLU after the output layer


def train(network, X_train, y_train, epochs=50):
    """Train with the Adam optimizer and mean squared error."""
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=50, shuffle=True)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001, weight_decay=0.001)
    loss_function = nn.MSELoss()
    for _ in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss_function(network(X_batch), y_batch).backward()
            optimizer.step()


def evaluate(network, X_test, y_test):
    """Print R2 and plot measured against predicted values."""
    with torch.no_grad():
        predicted = network(X_test).numpy()
    for i, name in enumerate(NAMES):
        print(f"{name}: R2 = {r2_score(y_test[:, i], predicted[:, i]):.4f}")
        plt.figure()
        plt.plot([0, 1], [0, 1], "--k")
        plt.plot(y_test[:, i], predicted[:, i], ".", markersize=5, alpha=0.2)
        plt.xlabel("True Value")
        plt.ylabel("Predicted Value")
        plt.show()
