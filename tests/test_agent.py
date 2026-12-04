"""Test de la boucle avec des outils simulés (aucun appel réseau, aucun modèle téléchargé)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage.agent import TriageAgent  # noqa: E402

PASSAGES = [{"id": "CARD-2", "service": "get_student_card", "titre": "Coût",
             "texte": "Si la carte est perdue, sa réédition coûte 10 €.", "source_url": "https://x.fr"}]


class FakeClassifier:
    def classify(self, text):
        return {"service": "get_student_card", "confiance": 0.9}


class FakeRetriever:
    def search(self, text, service=None, k=3):
        return list(PASSAGES)


class ScriptedClient:
    """Renvoie les brouillons prévus, dans l'ordre, et journalise comme GeminiClient."""

    def __init__(self, drafts):
        self.drafts, self.log = list(drafts), []

    def ask_json(self, prompt, role):
        self.log.append({"role": role, "input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0})
        return self.drafts.pop(0)


BAD = {"service": "get_student_card", "action": "repondre",
       "reponse": "Cela coûte 15 €.", "citations": ["CARD-2"]}
GOOD = {"service": "get_student_card", "action": "repondre",
        "reponse": "La réédition d'une carte perdue coûte 10 €.", "citations": ["CARD-2"]}


def make_agent(drafts):
    return TriageAgent(FakeClassifier(), FakeRetriever(), ScriptedClient(drafts), use_llm_review=False)


def test_failure_then_revision_is_verified():
    result = make_agent([BAD, GOOD]).run("J'ai perdu ma carte")
    assert result["status"] == "verified"
    assert result["attempts"] == 2
    verifs = [t for t in result["trace"] if t["step"] == "verify"]
    assert verifs[0]["ok"] is False and verifs[1]["ok"] is True


def test_three_failures_escalate():
    result = make_agent([BAD, BAD, BAD]).run("J'ai perdu ma carte")
    assert result["status"] == "escalated"
    assert result["final"]["action"] == "escalader_humain"
