"""Compare B0, B1 et l'agent sur les mêmes demandes -> reports/results.csv

Usage :  python scripts/evaluate.py            (test + cas difficiles)
         python scripts/evaluate.py --limit 5  (pour tester vite sans épuiser le quota)
"""
import argparse
import time

import pandas as pd
from _setup import build_tools

from triage.agent import TriageAgent, save_trace
from triage.config import LABELS, REPORTS_DIR
from triage.data import load_json
from triage.llm import GeminiClient
from triage.prompts import single_call_prompt
from triage.verify import check_rules

# Réponse type de la baseline B0 (pas de LLM)
TEMPLATE = "Bonjour, votre demande concerne le service « {} ». Elle lui a été transmise."


def load_cases(limit=None):
    cases = [{**r, "set": "test", "expected_action": "escalader_humain"} for r in load_json("test")]
    cases += [{**r, "set": "difficile"} for r in load_json("hard_cases")]
    return cases[:limit] if limit else cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pause", type=float, default=4.0, help="secondes entre demandes (quota Free Tier)")
    args = parser.parse_args()

    classifier, retriever = build_tools()
    faq = load_json("faq")
    client = GeminiClient()
    agent = TriageAgent(classifier, retriever, client)
    rows = []

    for i, case in enumerate(load_cases(args.limit)):
        text = case["text"]
        base = {"id": i, "set": case["set"], "text": text, "expected_service": case["label"],
                "expected_action": case["expected_action"]}

        # B0 : classifieur + réponse type
        start = time.perf_counter()
        pred = classifier.classify(text)["service"]
        rows.append({**base, "system": "B0", "service": pred, "action": "repondre",
                     "verified": None, "attempts": 0, "elapsed_s": time.perf_counter() - start,
                     "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                     "reponse": TEMPLATE.format(LABELS[pred])})

        # B1 : un seul appel LLM avec toute la FAQ, sans boucle (vérifié après coup avec les mêmes règles)
        n = len(client.log)
        start = time.perf_counter()
        try:
            out = client.ask_json(single_call_prompt(text, faq), role="single_call")
            ok = not check_rules(out, faq)
        except Exception as exc:
            out, ok = {"service": None, "action": None, "reponse": f"ERREUR {exc}"}, False
        call = client.log[n] if len(client.log) > n else {}
        rows.append({**base, "system": "B1", "service": out.get("service"), "action": out.get("action"),
                     "verified": ok, "attempts": 1, "elapsed_s": time.perf_counter() - start,
                     "llm_calls": 1, "input_tokens": call.get("input_tokens"),
                     "output_tokens": call.get("output_tokens"), "cost_usd": call.get("cost_usd"),
                     "reponse": out.get("reponse")})

        # Agent : boucle complète
        result = agent.run(text)
        save_trace(result, f"case{i:02d}")
        rows.append({**base, "system": "Agent", "service": result["final"].get("service"),
                     "action": result["final"].get("action"), "verified": result["status"] == "verified",
                     "attempts": result["attempts"], "elapsed_s": result["elapsed_s"],
                     "llm_calls": result["llm_calls"], "input_tokens": result["input_tokens"],
                     "output_tokens": result["output_tokens"], "cost_usd": result["cost_usd"],
                     "reponse": result["final"].get("reponse")})
        print(f"{i:02d} {case['set']:9s} B0={pred} | B1={out.get('service')} | "
              f"Agent={result['final'].get('service')} ({result['status']}, {result['attempts']} essai(s))")
        time.sleep(args.pause)

    df = pd.DataFrame(rows)
    # Comparaison Python (None == None compte comme correct pour les demandes hors service)
    df["service_ok"] = [a == b for a, b in zip(df["service"], df["expected_service"])]
    df["action_ok"] = [a == b for a, b in zip(df["action"], df["expected_action"])]
    REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(REPORTS_DIR / "results.csv", index=False)

    summary = df.groupby(["set", "system"]).agg(
        service_acc=("service_ok", "mean"), action_acc=("action_ok", "mean"),
        verified_rate=("verified", "mean"), mean_time_s=("elapsed_s", "mean"),
        llm_calls=("llm_calls", "sum"), input_tokens=("input_tokens", "sum"),
        output_tokens=("output_tokens", "sum"), cost_usd=("cost_usd", "sum"),
    ).round(3)
    summary.to_csv(REPORTS_DIR / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
