"""Outil 2 : recherche des passages FAQ les plus proches (RAG simple du lab 5)."""
import numpy as np

from triage.classifier import embed
from triage.config import TOP_K


class FaqRetriever:
    """Index en mémoire : un embedding par passage de la FAQ."""

    def __init__(self, faq):
        self.faq = faq
        self.vectors = embed([f"{p['titre']}. {p['texte']}" for p in faq])

    def search(self, text, service=None, k=TOP_K):
        """Renvoie les k passages les plus similaires (cosinus).

        Si `service` est donné, on cherche d'abord dans ce service ;
        on complète avec les autres passages si le service en a moins de k.
        """
        scores = self.vectors @ embed([text])[0]  # vecteurs normalisés : produit scalaire = cosinus
        order = np.argsort(-scores)
        if service:
            order = sorted(order, key=lambda i: self.faq[i]["service"] != service)  # tri stable
        return [
            {**self.faq[i], "score": round(float(scores[i]), 3)}
            for i in order[:k]
        ]
