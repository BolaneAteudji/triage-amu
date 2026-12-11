# Astra : l'assistante d'orientation de la scolarité AMU, projet réalisé lors du Hackathon Data Engineering AMU MAster2 data science   

Astra lit la demande d'un étudiant, l'envoie au bon service de l'université et propose une réponse qui s'appuie uniquement sur la FAQ officielle d'AMU. Avant d'être proposée, chaque réponse est vérifiée, et corrigée si besoin.

Projet réalisé pendant le hackathon du cours « Large Language Models in Data Science » (Aix-Marseille Université, 4 décembre 2026).

## Équipe

| Nom | Rôle |
| --- | --- |
| Diany Bolane | Produit, présentation et organisation Git et interface web|
| Jules Eveillard | Agent et appels au LLM |
| Kevin Loukanou | Vérification et évaluation |
| Bourama Nimaga | Données et baseline |

## Le problème

La scolarité reçoit chaque jour beaucoup de demandes d'étudiants, et une bonne partie arrive au mauvais endroit : une question sur la carte étudiante envoyée à la bibliothèque, une question d'emploi du temps envoyée aux inscriptions… Un agent passe du temps à trier ces messages et à répondre encore et encore aux mêmes questions.

Astra fait ce premier tri à sa place et lui prépare une réponse avec ses sources. Quand elle n'est pas sûre d'elle, elle ne prend pas le risque d'inventer : elle transmet la demande à un humain.

## Comment fonctionne Astra

Astra suit une boucle en quatre temps :

1. **Classer** : un modèle d'embeddings (MiniLM) associé à une régression logistique devine le service concerné, avec un score de confiance.
2. **Chercher** : Astra retrouve les quatres passages de la FAQ AMU les plus proches de la demande (RAG).
3. **Rédiger** : Gemini écrit une réponse en citant ces passages.
4. **Vérifier** : des règles Python contrôlent que les citations existent et que chaque chiffre ou lien vient bien de la FAQ. Un second appel à Gemini vérifie ensuite que chaque phrase est appuyée par une source.

Si la vérification échoue, Astra reçoit la liste précise des erreurs et réécrit sa réponse. Elle s'arrête dès qu'une réponse est validée, ou au bout de trois essais : la demande part alors vers un humain. Chaque étape est enregistrée dans une trace JSON, ce qui permet de rejouer et d'expliquer chaque décision.

## Installation

Sous Windows, avec Anaconda :

```sh
conda create -n triage python=3.11 -y
conda activate triage
pip install -r requirements.txt
copy .env.example .env
```

Ouvrez ensuite le fichier `.env` et collez votre clé Gemini (gratuite sur [Google AI Studio](https://aistudio.google.com/apikey)) après `GEMINI_API_KEY=`. Ce fichier n'est jamais commité.

## Lancer le projet

```sh
python -m pytest                    # tests automatiques, sans appel à l'API
python scripts/run_baseline.py      # baseline sans LLM : score du classifieur seul
python scripts/run_agent.py "On m'a volé ma carte étudiante, est-ce que je dois payer ?"
python scripts/evaluate.py          # comparaison complète des trois systèmes
```

Les résultats sont écrits dans `reports/` : `summary.csv` pour le tableau de comparaison, `results.csv` pour le détail demande par demande, et `traces/` pour la trace de chaque boucle.

## Discuter avec Astra

Pour tester Astra comme une messagerie, lancez l'interface de chat :

    python scripts/app.py

Ouvrez ensuite http://127.0.0.1:7860 dans votre navigateur et posez votre question. Sous chaque réponse, Astra affiche le service choisi, le statut (vérifiée ou transmise à un humain) et le nombre d'essais. Chaque message est traité seul : Astra ne garde pas la mémoire de la conversation, puisqu'elle trie les demandes une par une.

L'interface est faite avec Gradio et tourne uniquement en local. Elle utilise la clé Gemini de votre fichier `.env`.


## Ce qu'on compare

Pour savoir si la boucle vaut vraiment le coup, on compare Astra à deux systèmes plus simples, sur exactement les mêmes demandes :

| Système | Comment il choisit le service | Comment il répond | Appels au LLM |
| --- | --- | --- | --- |
| B0, sans LLM | MiniLM + régression logistique | une réponse type par service | 0 |
| B1, un seul appel | Gemini, avec toute la FAQ | rédigée en une fois, sans vérification | 1 |
| Astra | classifieur, puis Gemini | RAG, vérification et révision (3 essais max) | 2 à 7 |

## Résultats

| Système | Bon service | Réponses vérifiées | Temps moyen | Coût estimé (32 demandes) |
| --- | --- | --- | --- | --- |
| B0, sans LLM | 75 % (24/32) | sans objet | ≈ 20 ms | 0 $ |
| B1, un seul appel | 78 % (25/32) | 88 % (28/32) | ≈ 3,9 s | ≈ 0,024 $ |
| Astra | 94 % (30/32) | 100 % (32/32) | ≈ 9,8 s | ≈ 0,015 $ (1 demande non comptée) |
## Les données

- **Entraînement et test** : les demandes d'étudiants du lab 4 du cours (50 pour l'entraînement, 10 pour le développement, 20 pour le test final).
- **Cas difficiles** : des demandes écrites par l'équipe pour piéger Astra : ambiguës, hors sujet, ou qui exigent un chiffre précis.
- **FAQ** : des passages copiés depuis les pages publiques d'AMU, chacun avec l'adresse de sa source.

## Limites

- Les demandes de test sont synthétiques : elles ont été écrites pour le cours, ce ne sont pas de vrais mails d'étudiants.
- La FAQ est petite, 23 passages. Astra ne peut pas répondre mieux que ce qu'elle contient.
- Gemini en version gratuite a un quota limité, et ses réponses peuvent légèrement varier d'un lancement à l'autre.

## Organisation du code

```text
data/         demandes d'étudiants, cas difficiles et FAQ
src/triage/   le code d'Astra : classifieur, recherche, appel à Gemini, vérificateur, boucle
scripts/      les commandes à lancer
tests/        les tests automatiques
reports/      résultats et traces
```

## Méthode de travail

Chaque tâche a son issue sur GitHub, et chaque issue sa branche. Aucune modification n'arrive sur `main` sans une Pull Request relue par un coéquipier, et les tests tournent automatiquement sur GitHub à chaque PR. Aucune clé API n'est commitée.

Une partie du code s'inspire des labs du cours (`course_tools.py`, `week3_helpers.py`, `week5_helpers.py`).
