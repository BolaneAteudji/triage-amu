import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from triage.agent import TriageAgent  # noqa: E402
from triage.verify import check_rules  # noqa: E402

P = [{"id": "CARD-2", "service": "get_student_card", "titre": "Coût",
      "texte": "Si la carte est perdue, sa réédition coûte 10 €.", "source_url": "https://x.fr"}]
GOOD = {"service": "get_student_card", "action": "repondre",
        "reponse": "La réédition coûte 10 €.", "citations": ["CARD-2"]}


class C:
    def classify(self, t):
        return {"service": "get_student_card", "confiance": 0.9}


class R:
    def search(self, t, service=None, k=3):
        return list(P)


class Client:
    def __init__(self, outs):
        self.outs, self.log = list(outs), []

    def ask_json(self, prompt, role):
        self.log.append({"role": role, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0})
        out = self.outs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_substring_number_rejected():
    assert check_rules({**GOOD, "reponse": "La réédition coûte 1 €."}, P)


def test_review_crash_does_not_kill_loop():
    r = TriageAgent(C(), R(), Client([GOOD, ValueError("JSON invalide"), GOOD, {"appuyee": True}])).run("x")
    assert r["status"] == "verified" and r["attempts"] == 2


def test_list_output_does_not_kill_loop():
    r = TriageAgent(C(), R(), Client([[1], GOOD, {"appuyee": True}])).run("x")
    assert r["status"] == "verified"


def test_revision_after_review_rejection():
    r = TriageAgent(C(), R(), Client([GOOD, {"appuyee": False, "affirmations_non_appuyees": ["a"]},
                                      GOOD, {"appuyee": True}])).run("x")
    assert r["status"] == "verified" and r["attempts"] == 2
