"""Three small classification tasks. The test split is kept apart from the view that tuning code receives."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split

TASK_NAMES = ("breast_cancer", "synthetic_mid", "synthetic_noisy")


@dataclass(frozen=True)
class TrainView:
    """All a tuner is allowed to see."""
    name: str
    X: np.ndarray
    y: np.ndarray

    @property
    def classes(self) -> np.ndarray:
        return np.unique(self.y)


@dataclass(frozen=True)
class Task:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    def train_view(self) -> TrainView:
        return TrainView(self.name, self.X_train, self.y_train)


def _raw(name: str):
    if name == "breast_cancer":
        return load_breast_cancer(return_X_y=True)
    if name == "synthetic_mid":      # moderate noise, enough rows
        return make_classification(n_samples=2000, n_features=20, n_informative=8, n_redundant=4,
                                   flip_y=0.05, class_sep=0.8, random_state=11)
    if name == "synthetic_noisy":    # few rows, many useless features, 20% flipped labels, 3 classes: easy to overfit
        return make_classification(n_samples=1200, n_features=40, n_informative=5, n_redundant=5, n_classes=3,
                                   n_clusters_per_class=2, flip_y=0.20, class_sep=0.6, random_state=12)
    raise ValueError(f"unknown task {name!r}")


def load_task(name: str, seed: int = 0) -> Task:
    X, y = _raw(name)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    return Task(name, Xtr, ytr, Xte, yte)
