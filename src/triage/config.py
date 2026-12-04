"""Paramètres du projet, regroupés à un seul endroit."""
from pathlib import Path

# Dossiers du projet (calculés depuis ce fichier : marche quel que soit le dossier courant)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
TRACES_DIR = REPORTS_DIR / "traces"

# Les 5 services (mêmes labels que le lab 4)
LABELS = {
    "get_schedule": "Emploi du temps",
    "check_email": "Messagerie étudiante",
    "register_classes": "Inscriptions et scolarité",
    "get_student_card": "Carte étudiante",
    "find_library_info": "Bibliothèques universitaires",
}

# Actions possibles en sortie de l'agent
ACTIONS = ["repondre", "demander_precision", "escalader_humain"]

# Modèles
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL_DEFAULT = "gemini-3.5-flash-lite"

# Boucle agent
MAX_ATTEMPTS = 3          # nombre maximal de brouillons
CONFIDENCE_THRESHOLD = 0.6  # sous ce seuil, le classifieur n'est pas assez sûr
TOP_K = 3                 # nombre de passages FAQ retrouvés
MAX_REPLY_WORDS = 120
