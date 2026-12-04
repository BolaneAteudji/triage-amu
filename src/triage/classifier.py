"""Outil 1 et baseline B0 : embeddings sentence-transformers + régression logistique."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from triage.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_encoder():
    """Charge le modèle d'embeddings une seule fois (il est mis en cache)."""
    return SentenceTransformer(EMBEDDING_MODEL)


def embed(texts):
    """Transforme une liste de textes en matrice d'embeddings normalisés."""
    return get_encoder().encode(list(texts), normalize_embeddings=True)


class IntentClassifier:
    """Prédit le service concerné par une demande, avec une probabilité."""

    def __init__(self, random_state=0):
        self.model = LogisticRegression(max_iter=1000, random_state=random_state)

    def fit(self, texts, labels):
        self.model.fit(embed(texts), labels)
        return self

    def predict(self, texts):
        return list(self.model.predict(embed(texts)))

    def classify(self, text):
        """Outil utilisé par l'agent : renvoie le service et sa probabilité."""
        probas = self.model.predict_proba(embed([text]))[0]
        best = probas.argmax()
        return {"service": str(self.model.classes_[best]), "confiance": round(float(probas[best]), 3)}
