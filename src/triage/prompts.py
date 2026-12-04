"""Les prompts envoyés à Gemini, gardés à part pour pouvoir les réviser facilement."""
import json

from triage.config import LABELS, MAX_REPLY_WORDS


def _passages_block(passages):
    return "\n".join(f"[{p['id']}] ({p['service']}) {p['titre']} : {p['texte']}" for p in passages)


def draft_prompt(request, classification, passages, feedback=None, previous=None):
    """Prompt de rédaction. `feedback` contient les erreurs du vérificateur à corriger."""
    parts = [
        "Tu es l'assistant de la scolarité d'Aix-Marseille Université nommé Astra.",
        "Tu reçois la demande d'un étudiant. Tu dois choisir le service, l'action, et rédiger une réponse.",
        f"Services possibles : {json.dumps(LABELS, ensure_ascii=False)}",
        "Actions possibles : 'repondre' (la FAQ répond), 'demander_precision' (demande trop vague), "
        "'escalader_humain' (hors des services ou la FAQ ne contient pas la réponse).",
        f"Suggestion du classifieur : {classification['service']} (confiance {classification['confiance']}).",
        "Passages FAQ disponibles :",
        _passages_block(passages),
        "Règles :",
        "- N'utilise QUE les informations des passages. N'invente aucun chiffre, délai, lien ou démarche.",
        "- Cite dans 'citations' les id des passages utilisés (ex. [\"CARD-1\"]).",
        "- Si aucun passage ne répond, choisis 'escalader_humain' avec une réponse polie qui l'annonce.",
        f"- Réponse en français, polie, au vouvoiement, {MAX_REPLY_WORDS} mots maximum.",
        'Réponds uniquement en JSON : {"service": "<label ou null>", "action": "<action>", '
        '"reponse": "<texte>", "citations": ["<id>"]}',
        f"Demande de l'étudiant : {request}",
    ]
    if feedback:
        parts += [
            "ATTENTION : ton brouillon précédent a été REJETÉ par le vérificateur.",
            f"Brouillon précédent : {json.dumps(previous, ensure_ascii=False)}",
            "Erreurs à corriger : " + " ; ".join(feedback),
        ]
    return "\n".join(parts)


def review_prompt(reply, passages):
    """Prompt de relecture : chaque affirmation est-elle appuyée par un passage ?"""
    return "\n".join([
        "Tu es relecteur. Vérifie si chaque affirmation factuelle de la réponse est appuyée par les passages.",
        "Passages :",
        _passages_block(passages),
        f"Réponse à vérifier : {reply}",
        'Réponds uniquement en JSON : {"appuyee": true/false, "affirmations_non_appuyees": ["..."]}',
    ])


def single_call_prompt(request, faq):
    """Baseline B1 : un seul appel, toute la FAQ dans le contexte, pas de vérification."""
    return "\n".join([
        "Tu es l'assistant de la scolarité d'Aix-Marseille Université nommé Astra.",
        f"Services possibles : {json.dumps(LABELS, ensure_ascii=False)}",
        "FAQ complète :",
        _passages_block(faq),
        "Choisis le service, l'action ('repondre', 'demander_precision', 'escalader_humain') "
        "et rédige une réponse en français en citant les id utilisés.",
        'Réponds uniquement en JSON : {"service": "<label ou null>", "action": "<action>", '
        '"reponse": "<texte>", "citations": ["<id>"]}',
        f"Demande de l'étudiant : {request}",
    ])
