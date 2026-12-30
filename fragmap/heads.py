# Prediction heads: standardize, then multinomial logistic regression.
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import K
from .metrics import macro_f1

C_GRID = (0.01, 0.1, 1.0)


class Head:
    def __init__(self, C, max_iter=1000):
        self.C = C
        self.max_iter = max_iter
        self.converged = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.scaler = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=self.max_iter, class_weight="balanced")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.lr.fit(self.scaler.transform(X), np.asarray(y))
        self.converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return self

    def proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        P = self.lr.predict_proba(self.scaler.transform(X)).astype(np.float32)
        out = np.zeros((len(X), K), dtype=np.float32)
        out[:, self.lr.classes_] = P
        return out


def select_C(Xtr, ytr, Xval, yval, grid=C_GRID):
    """Pick C by macro-F1 on a validation set. Ties go to the smaller C."""
    best, best_score, table = None, -1.0, {}
    for C in grid:
        h = Head(C).fit(Xtr, ytr)
        s = macro_f1(yval, h.proba(Xval).argmax(axis=1))
        table[C] = s
        if s > best_score + 1e-12:
            best, best_score = C, s
    return best, table
