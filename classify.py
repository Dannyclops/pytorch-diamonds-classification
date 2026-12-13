"""Compare activation functions for a three-class diamonds classifier."""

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
ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "softplus": nn.Softplus}


def load_dataset(path):
    raw = pd.read_csv(path, usecols=[*FEATURES, "color"])
    selected = raw[raw["color"].isin(COLORS)].head(500)
    if len(selected) != 500 or selected[FEATURES].isna().any().any():
        raise ValueError("Expected 500 complete observations in colors E, H, and J.")
    features = selected[FEATURES].to_numpy(dtype=np.float32)
    labels = pd.Categorical(selected["color"], categories=COLORS).codes.astype(np.int64)
    return features, labels


def cross_validate(features, labels, activation, epochs, seed):
    folds = np.array_split(np.random.RandomState(seed).permutation(len(labels)), 10)
    predictions = np.empty_like(labels)
    majority_predictions = np.empty_like(labels)
    fold_accuracies = []

    for fold_index, validation_indices in enumerate(folds):
        train_indices = np.concatenate([fold for index, fold in enumerate(folds) if index != fold_index])
        scaler = StandardScaler().fit(features[train_indices])
        train_x = torch.from_numpy(scaler.transform(features[train_indices]))
        train_y = torch.from_numpy(labels[train_indices])
        validation_x = torch.from_numpy(scaler.transform(features[validation_indices]))

        torch.manual_seed(seed + fold_index)
        model = nn.Sequential(nn.Linear(2, 16), activation(), nn.Linear(16, len(COLORS)))
        loss_function = nn.CrossEntropyLoss()
        optimizer = torch.optim.RMSprop(model.parameters(), lr=0.02, alpha=0.9)

        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(train_x), train_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            predicted = model(validation_x).argmax(dim=1).numpy()
        predictions[validation_indices] = predicted
        majority_predictions[validation_indices] = np.bincount(
            labels[train_indices], minlength=len(COLORS)
        ).argmax()
        fold_accuracies.append(np.mean(predicted == labels[validation_indices]))

    return np.array(fold_accuracies), predictions, majority_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the seaborn diamonds.csv file")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    features, labels = load_dataset(args.csv)
    print("Class counts:", dict(zip(COLORS, np.bincount(labels, minlength=len(COLORS)).tolist())))
    for name, activation in ACTIVATIONS.items():
        folds, predictions, majority = cross_validate(features, labels, activation, args.epochs, args.seed)
        print(f"\n{name}: mean fold accuracy {folds.mean():.2%}, standard deviation {folds.std():.2%}")
        print(f"Training-fold majority baseline: {np.mean(majority == labels):.2%}")
        print(f"Out-of-fold confusion matrix (rows: true; columns: predicted; order: {COLORS}):")
        print(confusion_matrix(labels, predictions, labels=np.arange(len(COLORS))))


if __name__ == "__main__":
    main()
