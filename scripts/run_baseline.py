"""Baseline B0 : entraîne le classifieur sur train et l'évalue sur dev et test.

Lancer depuis la racine du projet :  python scripts/run_baseline.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.metrics import accuracy_score, classification_report, f1_score  # noqa: E402

from triage.classifier import IntentClassifier  # noqa: E402
from triage.data import load_split  # noqa: E402


def main():
    train_x, train_y = load_split("train")
    clf = IntentClassifier().fit(train_x, train_y)

    for split in ["dev", "test"]:
        x, y = load_split(split)
        start = time.perf_counter()
        pred = clf.predict(x)
        elapsed = time.perf_counter() - start
        print(f"\n=== B0 sur {split} ({len(x)} demandes, {elapsed:.2f} s) ===")
        print(f"accuracy = {accuracy_score(y, pred):.2f}   F1 macro = {f1_score(y, pred, average='macro'):.2f}")
        if split == "test":
            print(classification_report(y, pred, zero_division=0))
            for text, true, p in zip(x, y, pred):
                if true != p:
                    print(f"ERREUR  {text!r}  attendu={true}  prédit={p}")


if __name__ == "__main__":
    main()
