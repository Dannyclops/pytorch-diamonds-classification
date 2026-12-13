"""Run the submitted PyTorch diamond color classifier as a command-line experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn


COLORS = ("E", "H", "J")
FEATURES = ["carat", "price"]


def load_dataset(path):
    raw = pd.read_csv(path, usecols=[*FEATURES, "color"])
    selected = raw[raw["color"].isin(COLORS)].head(500).dropna()
    if len(selected) != 500:
        raise ValueError("The coursework experiment requires 500 complete observations in colors E, H, and J.")
    features = selected[FEATURES].to_numpy(dtype=float)
    labels = pd.Categorical(selected["color"], categories=COLORS).codes.astype(np.int64)
    return features, labels


def cross_validate(features, labels, epochs, seed):
    # The submitted notebook seeded Torch once and reused its random stream across folds.
    torch.manual_seed(seed)
    folds = np.array_split(np.random.RandomState(seed).permutation(len(labels)), 10)
    predictions = np.empty_like(labels)
    fold_accuracies = []

    for fold_index, validation_indices in enumerate(folds):
        train_indices = np.concatenate([fold for index, fold in enumerate(folds) if index != fold_index])
        scaler = StandardScaler().fit(features[train_indices])
        train_x = torch.tensor(scaler.transform(features[train_indices]), dtype=torch.float32)
        train_y = torch.tensor(labels[train_indices], dtype=torch.long)
        validation_x = torch.tensor(scaler.transform(features[validation_indices]), dtype=torch.float32)

        model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, len(COLORS)))
        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.RMSprop(model.parameters(), lr=0.02, alpha=0.9, eps=1e-8)

        for _ in range(epochs):
            model.train()
            order = torch.randperm(len(train_x))
            optimizer.zero_grad()
            loss = loss_function(model(train_x[order]), train_y[order])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            predicted = model(validation_x).argmax(dim=1).numpy()
        predictions[validation_indices] = predicted
        accuracy = np.mean(predicted == labels[validation_indices])
        fold_accuracies.append(accuracy)
        print(f"Fold {fold_index + 1}/10: validation accuracy = {accuracy:.3f}")

    return np.array(fold_accuracies), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the seaborn diamonds.csv file")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(1)
    features, labels = load_dataset(args.csv)
    print("Class counts:", dict(zip(COLORS, np.bincount(labels, minlength=len(COLORS)).tolist())))
    folds, predictions = cross_validate(features, labels, args.epochs, args.seed)
    print(f"PyTorch 10-fold CV accuracy: {folds.mean():.3f} ± {folds.std():.3f}")
    print(f"Out-of-fold confusion matrix (rows: true; columns: predicted; order: {COLORS}):")
    print(confusion_matrix(labels, predictions, labels=np.arange(len(COLORS))))


if __name__ == "__main__":
    main()
