"""Outil 4 : vérification du brouillon, indépendante du LLM qui rédige.

1. Règles Python déterministes (toujours).
2. Relecture par un second appel LLM (optionnelle) : la réponse est-elle appuyée par la FAQ ?
"""
import re

from triage.config import ACTIONS, LABELS, MAX_REPLY_WORDS
from triage.prompts import review_prompt

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
URL = re.compile(r"https?://[^\s)\]]+")


def check_rules(draft, passages):
    """Renvoie la liste des erreurs trouvées (liste vide = brouillon conforme)."""
    if not isinstance(draft, dict):
        return ["la sortie n'est pas un objet JSON"]
    errors = []
    missing = {"service", "action", "reponse", "citations"} - set(draft)
    if missing:
        return [f"champs manquants : {sorted(missing)}"]

    action, reply, citations = draft["action"], draft["reponse"] or "", draft["citations"] or []
    if action not in ACTIONS:
        errors.append(f"action inconnue '{action}', choisir parmi {ACTIONS}")
    if draft["service"] is not None and draft["service"] not in LABELS:
        errors.append(f"service inconnu '{draft['service']}'")
    if not reply.strip():
        errors.append("réponse vide")
    if len(reply.split()) > MAX_REPLY_WORDS:
        errors.append(f"réponse trop longue ({len(reply.split())} mots > {MAX_REPLY_WORDS})")

    known = {p["id"]: p for p in passages}
    invented = [c for c in citations if c not in known]
    if invented:
        errors.append(f"citations inventées (absentes des passages retrouvés) : {invented}")

    if action == "repondre":
        if draft["service"] is None:
            errors.append("action 'repondre' sans service")
        if not citations:
            errors.append("action 'repondre' sans aucune citation")
        cited_text = " ".join(known[c]["texte"] + " " + known[c]["source_url"]
                              for c in citations if c in known)
        # Chaque nombre (entier, pas une sous-chaîne) et chaque lien doit figurer dans un passage cité
        cited_numbers = set(NUMBER.findall(cited_text))
        for number in NUMBER.findall(reply):
            if number not in cited_numbers:
                errors.append(f"le nombre '{number}' n'apparaît dans aucun passage cité")
        for url in URL.findall(reply):
            if url.rstrip(".,;:") not in cited_text:
                errors.append(f"le lien '{url}' n'apparaît dans aucun passage cité")
    return errors


def llm_review(draft, passages, client):
    """Second avis par LLM ; renvoie la liste des affirmations non appuyées."""
    cited = [p for p in passages if p["id"] in (draft.get("citations") or [])] or passages
    review = client.ask_json(review_prompt(draft["reponse"], cited), role="review")
    if review.get("appuyee") is True:
        return []
    return [f"affirmation non appuyée par la FAQ : {a}"
            for a in review.get("affirmations_non_appuyees") or ["(non précisée)"]]


def verify(draft, passages, client=None):
    """Vérification complète. Le relecteur LLM n'est appelé que si les règles passent."""
    errors = check_rules(draft, passages)
    if not errors and client is not None and draft.get("action") == "repondre":
        errors = llm_review(draft, passages, client)
    return {"ok": not errors, "errors": errors}
