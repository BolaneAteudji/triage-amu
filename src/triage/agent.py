"""La boucle agent : outils -> observation -> vérification -> révision ou arrêt.

Chaque étape est ajoutée à `trace`, sauvegardée ensuite en JSON pour la démo.
"""
import json
import time
from datetime import datetime, timezone

from triage.config import CONFIDENCE_THRESHOLD, MAX_ATTEMPTS, TRACES_DIR
from triage.prompts import draft_prompt
from triage.verify import verify

QUOTA_WAIT_S = 20  # pause avant de réessayer si l'API répond « quota dépassé »


def _wait_if_quota(exc):
    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
        time.sleep(QUOTA_WAIT_S)


class TriageAgent:
    def __init__(self, classifier, retriever, client, use_llm_review=True, max_attempts=MAX_ATTEMPTS):
        self.classifier = classifier        # outil 1
        self.retriever = retriever          # outil 2
        self.client = client                # outil 3 (rédaction) et relecteur
        self.use_llm_review = use_llm_review
        self.max_attempts = max_attempts

    def run(self, request):
        start = time.perf_counter()
        calls_before = len(self.client.log)
        trace = []

        def log(step, **data):
            trace.append({"step": step, **data})

        # Outil 1 : classification
        classification = self.classifier.classify(request)
        unsure = classification["confiance"] < CONFIDENCE_THRESHOLD
        log("classify", result=classification, unsure=unsure)

        # Outil 2 : recherche FAQ (sans filtre de service si le classifieur hésite)
        passages = self.retriever.search(request, service=None if unsure else classification["service"])
        log("search_faq", service_filter=None if unsure else classification["service"],
            result=[p["id"] for p in passages])

        draft, feedback, status = None, None, "escalated"
        for attempt in range(1, self.max_attempts + 1):
            # Outil 3 : rédaction (avec le feedback de l'essai précédent s'il y en a un)
            try:
                new_draft = self.client.ask_json(
                    draft_prompt(request, classification, passages, feedback, draft), role="draft")
                if not isinstance(new_draft, dict):
                    raise ValueError("la sortie n'est pas un objet JSON")
            except Exception as exc:  # JSON invalide, quota, timeout : on le compte comme un échec
                log("draft", attempt=attempt, error=str(exc))
                feedback = [f"erreur technique : {exc}. Renvoyer un JSON valide."]
                _wait_if_quota(exc)
                continue
            draft = new_draft
            log("draft", attempt=attempt, result=draft)

            # Recherche supplémentaire si le LLM a choisi un autre service que le classifieur
            if (draft.get("action") == "repondre" and draft.get("service")
                    and draft["service"] not in {p["service"] for p in passages}):
                extra = self.retriever.search(request, service=draft["service"])
                passages += [p for p in extra if p["id"] not in {q["id"] for q in passages}]
                log("search_faq", service_filter=draft["service"], result=[p["id"] for p in extra],
                    reason="service choisi par le LLM absent des passages")

            # Outil 4 : vérification indépendante
            try:
                check = verify(draft, passages, self.client if self.use_llm_review else None)
            except Exception as exc:  # relecture impossible : le brouillon n'est PAS considéré vérifié
                log("verify", attempt=attempt, ok=False, errors=[], technical_error=str(exc))
                feedback = None
                _wait_if_quota(exc)
                continue
            log("verify", attempt=attempt, ok=check["ok"], errors=check["errors"])
            if check["ok"]:
                status = "verified"
                break
            feedback = check["errors"]

        if status != "verified":
            log("stop", reason=f"{self.max_attempts} essais sans validation : escalade vers un humain")
            draft = {"service": classification["service"], "action": "escalader_humain",
                     "reponse": "Votre demande a été transmise à un agent de la scolarité.",
                     "citations": [], "brouillon_rejete": draft}
        else:
            log("stop", reason=f"vérifié à l'essai {attempt}")

        calls = self.client.log[calls_before:]
        return {
            "request": request,
            "status": status,
            "final": draft,
            "attempts": sum(1 for t in trace if t["step"] == "draft"),
            "elapsed_s": round(time.perf_counter() - start, 3),
            "llm_calls": len(calls),
            "input_tokens": _sum(calls, "input_tokens"),
            "output_tokens": _sum(calls, "output_tokens"),
            "cost_usd": _sum(calls, "cost_usd"),
            "trace": trace,
        }


def _sum(calls, field):
    """Somme d'un champ ; None si une valeur est inconnue (on n'invente pas)."""
    values = [c[field] for c in calls]
    return sum(values) if values and all(v is not None for v in values) else None


def save_trace(result, name):
    """Écrit la trace dans reports/traces/<horodatage>_<name>.json et renvoie le chemin."""
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = TRACES_DIR / f"{stamp}_{name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
