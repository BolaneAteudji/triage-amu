"""Choisit CONFIDENCE_THRESHOLD par validation croisée sur train + dev (jamais sur test). Sans API.

Usage :  python scripts/tune_threshold.py
"""
import numpy as np
from _setup import load_split
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from triage.classifier import embed


def threshold_table(probas, classes, labels, thresholds):
    """Pour chaque seuil : part des demandes filtrées par service et accuracy sur celles-ci."""
    conf = probas.max(axis=1)
    correct = np.asarray(classes)[probas.argmax(axis=1)] == np.asarray(labels)
    rows = []
    for t in thresholds:
        kept = conf >= t
        rows.append((float(t), float(kept.mean()), float(correct[kept].mean()) if kept.any() else None))
    return rows


def main():
    texts, labels = load_split("train")
    dev_texts, dev_labels = load_split("dev")
    texts, labels = texts + dev_texts, labels + dev_labels
    folds = min(5, min(labels.count(c) for c in set(labels)))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    probas = cross_val_predict(LogisticRegression(max_iter=1000), embed(texts), labels,
                               cv=cv, method="predict_proba")
    print(f"{len(texts)} demandes, {folds} plis")
    print("seuil | couverture | accuracy des demandes filtrées")
    for t, cover, acc in threshold_table(probas, sorted(set(labels)), labels, np.arange(0.2, 0.85, 0.05)):
        print(f"{t:.2f}  | {cover:10.0%} | {'-' if acc is None else f'{acc:.0%}'}")


if __name__ == "__main__":
    main()
