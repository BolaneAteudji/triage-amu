"""Démo : traite une demande et affiche la trace de la boucle.

Usage :  python scripts/run_agent.py "J'ai perdu ma carte étudiante, combien ça coûte ?"
"""
import json
import sys

from _setup import build_tools

from triage.agent import TriageAgent, save_trace
from triage.llm import GeminiClient


def main():
    request = sys.argv[1] if len(sys.argv) > 1 else "On m'a volé ma carte étudiante, est-ce que je dois payer ?"
    classifier, retriever = build_tools()
    agent = TriageAgent(classifier, retriever, GeminiClient())
    result = agent.run(request)

    for step in result["trace"]:
        print(json.dumps(step, ensure_ascii=False))
    print("\nSTATUT :", result["status"], "| essais :", result["attempts"],
          "| temps :", result["elapsed_s"], "s | tokens :", result["input_tokens"], "+", result["output_tokens"])
    print("RÉPONSE :", result["final"]["reponse"])
    print("Trace sauvegardée :", save_trace(result, "demo"))


if __name__ == "__main__":
    main()
