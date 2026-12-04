"""Appel à Gemini avec mesure du temps, des tokens et du coût estimé."""
import json
import os
import time

from triage.config import GEMINI_MODEL_DEFAULT, ROOT

# Tarifs payants en USD par million de tokens, repris du lab 5 (vérifiés le 2026-10-21).
# Avec une clé Free Tier, rien n'est facturé : ce coût est une estimation de référence.
PRICES = {"gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50}}


class GeminiClient:
    """Petit adaptateur : prompt -> JSON (dict), et garde un journal de chaque appel."""

    def __init__(self, model=None, timeout_ms=30_000):
        from dotenv import load_dotenv
        from google import genai

        load_dotenv(ROOT / ".env")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY manquante : copier .env.example en .env et la remplir")
        self.model = model or os.getenv("GEMINI_MODEL") or GEMINI_MODEL_DEFAULT
        self.client = genai.Client(api_key=api_key, http_options={"timeout": timeout_ms})
        self.log = []  # une ligne par appel : rôle, temps, tokens, coût, erreur

    def ask_json(self, prompt, role):
        """Envoie le prompt et renvoie la réponse JSON sous forme de dict.

        Une réponse qui n'est pas du JSON valide lève une ValueError :
        l'agent la traite comme un échec à réviser.
        """
        start = time.perf_counter()
        response, error = None, None
        try:
            response = self._generate(prompt)            
            text = response.text or ""
            return json.loads(text)
        except json.JSONDecodeError as exc:
            error = f"JSON invalide : {exc}"
            raise ValueError(error) from exc
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._record(role, response, time.perf_counter() - start, error)

    def _generate(self, prompt):
        """Réessaie si Gemini est surchargé (503) ou si le quota est atteint (429)."""
        for wait in (5, 15, 30, None):
            try:
                return self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={"response_mime_type": "application/json", "temperature": 0.2,
                            "max_output_tokens": 1024},
                )
            except Exception as exc:
                if wait is None or not any(code in str(exc) for code in ("503", "429")):
                    raise
                print(f"Gemini indisponible, nouvel essai dans {wait} s")
                time.sleep(wait)
    
    def _record(self, role, response, elapsed_s, error):
        usage = getattr(response, "usage_metadata", None)
        tokens_in = getattr(usage, "prompt_token_count", None)
        tokens_out = (getattr(usage, "candidates_token_count", None) or 0) + (
            getattr(usage, "thoughts_token_count", None) or 0)
        rates = PRICES.get(self.model)
        cost = None
        if rates and tokens_in is not None:
            cost = (tokens_in * rates["input"] + tokens_out * rates["output"]) / 1_000_000
        self.log.append({"role": role, "elapsed_s": round(elapsed_s, 3), "input_tokens": tokens_in,
                         "output_tokens": tokens_out if usage else None,
                         "cost_usd": cost, "error": error})
