"""Issue 2 : score de la baseline B0 (MiniLM + régression logistique, sans LLM).

Entraîne le classifieur sur data/train.json (le même que l'agent, voir _setup.py)
et le mesure sur dev, test et, avec --hard, sur les cas difficiles qui ont un service.
On garde le découpage fixe du lab 4 (train / dev / test) pour que Kevin compare
B0, B1 et Astra sur exactement les mêmes demandes.

Lancer depuis la racine du projet :
    python scripts/b0_baseline.py            # dev + test
    python scripts/b0_baseline.py --hard     # + cas difficiles
Sortie : reports/b0_scores.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.metrics import accuracy_score, classification_report, f1_score  # noqa: E402

from triage.classifier import IntentClassifier  # noqa: E402
from triage.config import REPORTS_DIR  # noqa: E402
from triage.data import load_json, load_split  # noqa: E402


def load_hard():
    """Cas difficiles qui ont un service attendu (on ignore les hors sujet, label null)."""
    rows = [r for r in load_json("hard_cases") if r.get("label")]
    return [r["text"] for r in rows], [r["label"] for r in rows]


def score(clf, x, y):
    start = time.perf_counter()
    pred = clf.predict(x)
    elapsed = time.perf_counter() - start
    return {
        "n": len(x),
        "accuracy": round(accuracy_score(y, pred), 3),
        "f1_macro": round(f1_score(y, pred, average="macro", zero_division=0), 3),
        "temps_s": round(elapsed, 3),
        "par_service": classification_report(y, pred, output_dict=True, zero_division=0),
        "erreurs": [
            {"text": t, "attendu": a, "predit": p} for t, a, p in zip(x, y, pred) if a != p
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hard", action="store_true", help="évalue aussi les cas difficiles")
    args = parser.parse_args()

    train_x, train_y = load_split("train")
    clf = IntentClassifier().fit(train_x, train_y)

    splits = {"dev": load_split("dev"), "test": load_split("test")}
    if args.hard:
        splits["difficile"] = load_hard()

    results = {"modele": "all-MiniLM-L6-v2 + LogisticRegression", "train": len(train_x)}
    for name, (x, y) in splits.items():
        res = score(clf, x, y)
        results[name] = res
        print(f"\n=== B0 sur {name} ({res['n']} demandes, {res['temps_s']:.2f} s) ===")
        print(f"accuracy = {res['accuracy']:.2f}   F1 macro = {res['f1_macro']:.2f}")
        for e in res["erreurs"]:
            print(f"  ERREUR  {e['text']!r}  attendu={e['attendu']}  prédit={e['predit']}")

    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / "b0_scores.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nScores écrits dans {out}")


if __name__ == "__main__":
    main()
