"""Interface de chat pour Astra (Gradio)."""
import gradio as gr
from _setup import build_tools

from triage.agent import TriageAgent
from triage.llm import GeminiClient

# On construit l'agent une seule fois, au démarrage.
classifier, retriever = build_tools()
agent = TriageAgent(classifier, retriever, GeminiClient())


def repondre(message, historique):
    """Envoie la demande à Astra et renvoie sa réponse."""
    result = agent.run(message)
    reponse = result["final"]["reponse"]
    infos = (f"\n\n---\nService : {result['final'].get('service')} | "
             f"statut : {result['status']} | essais : {result['attempts']}")
    return reponse + infos


gr.ChatInterface(
    repondre,
    title="Astra, l'assistante de la scolarité AMU",
    examples=["J'ai perdu ma carte étudiante, combien ça coûte ?",
              "Où trouver mon emploi du temps ?"],
).launch()
