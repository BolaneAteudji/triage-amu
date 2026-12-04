"""Construction commune des outils (utilisé par les scripts)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage.classifier import IntentClassifier  # noqa: E402
from triage.data import load_json, load_split  # noqa: E402
from triage.retrieval import FaqRetriever  # noqa: E402


def build_tools():
    """Entraîne le classifieur (B0) et indexe la FAQ."""
    classifier = IntentClassifier().fit(*load_split("train"))
    retriever = FaqRetriever(load_json("faq"))
    return classifier, retriever
