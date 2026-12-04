"""Chargement des données JSON du dossier data/."""
import json

from triage.config import DATA_DIR


def load_json(name):
    """Charge data/<name>.json et renvoie une liste de dictionnaires."""
    with open(DATA_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def load_split(name):
    """Renvoie (textes, labels) pour 'train', 'dev' ou 'test'."""
    rows = load_json(name)
    return [r["text"] for r in rows], [r["label"] for r in rows]
