# TriageAMU

# Astra : l'assistante d'orientation de la scolarité AMU

Astra est un assistant LLM qui route les demandes des étudiants d'Aix-Marseille Université vers le bon service


Il route les demandes des étudiants d'Aix-Marseille Université vers le bon service
et rédige une réponse **appuyée sur la FAQ**, vérifiée puis révisée par une boucle agent (3 essais maximum).

Projet du hackathon « Large Language Models in Data Science » (AMU, 4 décembre 2026).

## Équipe :
          - Diany Bolane
          - Jules EVEILLARD
          - Kevin LOUKANOU
          - Bourama NIMAGA

## Problème

La scolarité reçoit beaucoup de demandes mal adressées. TriageAMU :

1. identifie le service concerné (emploi du temps, messagerie, inscriptions, carte étudiante, BU) ;
2. retrouve les passages utiles de la FAQ ;
3. rédige une réponse avec citations ;
4. vérifie la réponse et la corrige si besoin, ou passe la main à un humain.

## Installation

```sh
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env               # puis coller la clé GEMINI_API_KEY dans .env
```

## Lancer

```sh
python scripts/run_baseline.py                 # B0 seul, sans API : accuracy sur dev et test
python scripts/run_agent.py "J'ai perdu ma carte étudiante, combien ça coûte ?"   # démo + trace
python scripts/evaluate.py --limit 3           # essai rapide de la comparaison
python scripts/evaluate.py                     # B0 / B1 / agent sur test + cas difficiles
python -m pytest                               # tests hors ligne (vérificateur et boucle)
```

Sorties : `reports/results.csv` (une ligne par demande et par système), `reports/summary.csv`
(tableau de comparaison) et `reports/traces/*.json` (une trace de boucle par demande).

## Systèmes comparés

| Système | Routage | Réponse | Appels LLM |
| --- | --- | --- | --- |
| B0 | MiniLM + régression logistique | modèle de réponse fixe | 0 |
| B1 | un appel Gemini avec toute la FAQ | rédigée en un coup, sans vérification | 1 |
| Agent | classifieur, puis Gemini | RAG + vérificateur (règles + relecture LLM) + révision, 3 essais max | 2 à 7 |

Le vérificateur rejette un brouillon si : JSON incomplet, service ou action inconnus, citation absente
des passages retrouvés, nombre ou lien absent des passages cités, réponse vide ou trop longue,
ou affirmation jugée non appuyée par le relecteur LLM. Les erreurs sont renvoyées au LLM pour la révision.

## Structure

```text
data/        train/dev/test (lab 4), hard_cases.json, faq.json (pages AMU)
src/triage/  config, data, classifier (outil 1), retrieval (outil 2), llm, verify, agent
scripts/     points d'entrée (baseline, évaluation)
notebooks/   démo
reports/     results.csv, traces/ (une trace JSON par demande), slides
tests/       tests pytest
```

## Données

- `train.json`, `dev.json` : demandes synthétiques du notebook `week_4_classification.ipynb` du cours.
- `test.json` : `data/eval_data_week4.py` du cours (20 demandes, 4 par service).
- `hard_cases.json` : cas difficiles écrits par l'équipe (ambigus, hors sujet, faits précis).
- `faq.json` : passages copiés des pages AMU archivées par le lab 5 (21 octobre 2026), avec leur URL source.
  À compléter : passages pour l'emploi du temps et la messagerie.

## Résultats

À compléter : tableau B0 / B1 / agent (qualité, temps, tokens, coût) et trace d'une boucle.

## Code réutilisé

Inspiré des labs du cours (`labs/course_tools.py`, `labs/week5_helpers.py`, `labs/week3_helpers.py`).
