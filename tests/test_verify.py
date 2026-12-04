"""Tests du vérificateur (aucun appel réseau). Lancer : python -m pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage.verify import check_rules  # noqa: E402

PASSAGES = [{"id": "CARD-2", "service": "get_student_card", "titre": "Coût",
             "texte": "Si la carte est perdue, sa réédition coûte 10 €.", "source_url": "https://x.fr"}]


def draft(**changes):
    base = {"service": "get_student_card", "action": "repondre",
            "reponse": "La réédition d'une carte perdue coûte 10 €.", "citations": ["CARD-2"]}
    return {**base, **changes}


def test_good_draft_passes():
    assert check_rules(draft(), PASSAGES) == []


def test_invented_citation_is_rejected():
    assert any("inventées" in e for e in check_rules(draft(citations=["CARD-9"]), PASSAGES))


def test_invented_number_is_rejected():
    errors = check_rules(draft(reponse="La réédition coûte 15 €."), PASSAGES)
    assert any("'15'" in e for e in errors)


def test_unknown_service_and_missing_fields():
    assert check_rules(draft(service="cantine"), PASSAGES)
    assert check_rules({"reponse": "x"}, PASSAGES)
