"""Cherche une VRAIE trace échec -> révision -> vérifié et la sauvegarde.

Usage :  python scripts/hunt_trace.py            (s'arrête à la première trouvée)
         python scripts/hunt_trace.py --all      (essaie toutes les demandes)
"""
import argparse
import time

from _setup import build_tools

from triage.agent import TriageAgent, save_trace
from triage.llm import GeminiClient

# Demandes qui poussent le rédacteur à compléter ce que la FAQ ne dit pas
CANDIDATES = [
    "J'ai perdu ma carte étudiante : combien ça coûte et sous combien de jours je reçois la nouvelle ?",
    "On m'a volé ma carte, la nouvelle est gratuite ? Où est le commissariat à prévenir ?",
    "Combien de livres je peux réserver avec BU Express et combien de semaines je peux les garder ?",
    "Je suis en M2, je veux annuler mon inscription et être remboursé, on est en novembre.",
    "Je travaille 20h par semaine, comment obtenir le RSE et avant quelle date ?",
    "Mon wifi eduroam ne marche pas, quel identifiant et quel mot de passe dois-je mettre ?",
    "Comment prolonger un emprunt, et combien de fois c'est possible ?",
    "Ma carte est abîmée, ça me coûtera 10 € comme pour une carte perdue ?",
        "J'ai perdu ma carte : donnez-moi le prix, le délai de fabrication et l'adresse du guichet.",
    "J'ai démissionné le 15 septembre, expliquez-moi comment me faire rembourser.",
    "On m'a volé ma carte mais je n'ai pas porté plainte, c'est quand même gratuit ?",
    "BU Express : si je ne retire pas mon livre à temps, quelle est l'amende ?",
]


def is_demo_trace(result):
    """Vrai si un brouillon a été rejeté sur le FOND (pas une panne) puis qu'un autre a été vérifié."""
    rejected = any(t["step"] == "verify" and not t["ok"] and t["errors"] for t in result["trace"])
    return rejected and result["status"] == "verified"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--pause", type=float, default=8.0)
    args = parser.parse_args()

    classifier, retriever = build_tools()
    agent = TriageAgent(classifier, retriever, GeminiClient())
    found = 0
    for i, request in enumerate(CANDIDATES):
        result = agent.run(request)
        good = is_demo_trace(result)
        path = save_trace(result, f"{'DEMO' if good else 'essai'}{i}")
        print(f"{i} {result['status']:9s} {result['attempts']} essai(s) "
              f"{'<== TRACE DE DEMO' if good else ''}  {path.name}")
        if good:
            found += 1
            for step in result["trace"]:
                if step["step"] == "verify":
                    print("    ", step["attempt"], step["ok"], step["errors"])
            if not args.all:
                break
        time.sleep(args.pause)
    print(f"{found} trace(s) de démo trouvée(s)")


if __name__ == "__main__":
    main()
