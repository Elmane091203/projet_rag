# Projet RAG — Télécommunications 5G

TP ISI Master GL — Intelligence Artificielle  
Comparaison de 6 approches RAG sur un corpus technique 5G/3GPP.

---

## Vue d'ensemble

| Phase | Description | Statut |
|-------|-------------|--------|
| 0 | Corpus 5G (32 docs .txt) | ✅ Fait |
| 1 | Preprocessing & Chunking | ✅ Fait |
| 2 | Approche 1 — Sans RAG (baseline) | ✅ Testé |
| 3 | Approche 2 — RAG Simple (FAISS) | ✅ Testé |
| 4 | Approche 3 — Reranking (Cross-Encoder) | ✅ Testé |
| 5 | Approche 4 — Hybrid Search (BM25 + FAISS + RRF) | ✅ Testé |
| 6 | Approche 5 — Fine-tuning QLoRA | 🔲 GPU requis |
| 7 | Approche 6 — Fine-tuning + RAG hybride | 🔲 GPU requis |
| 8 | Évaluation RAGAS comparative | 🔲 Après phases 2-5 |

### Stratégie langue

```
Questions utilisateur  →  Français
Corpus / Documents     →  Anglais (technique 3GPP)
Réponses LLM           →  Français
Embeddings             →  Multilingues (cross-lingual retrieval)
```

---

## Prérequis système

- Python 3.10 ou 3.11
- [Ollama](https://ollama.ai) installé et en cours d'exécution
- 8 Go de RAM minimum (16 Go recommandés pour le RAG + embeddings)
- GPU avec ≥ 8 Go VRAM uniquement pour les phases 6 et 7 (fine-tuning)

> **Stockage** : les modèles Ollama (~4 Go) et le cache HuggingFace (~2 Go) peuvent être déplacés sur un disque externe si l'espace est limité :
> ```powershell
> $env:OLLAMA_MODELS    = "D:\ollama_models"   # avant ollama serve
> $env:HF_HOME          = "D:\hf_cache"        # avant python app.py / run_all.py
> ```

---

## Installation

### 1. Créer et activer l'environnement virtuel

**Windows (PowerShell / CMD) :**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS / WSL :**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> L'invite de commande doit afficher `(.venv)` pour confirmer que l'environnement est actif.  
> Pour désactiver à tout moment : `deactivate`

### 2. Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> L'installation prend 5 à 10 minutes selon votre connexion.

### 3. Configurer les variables d'environnement

```bash
cp .env.example .env   # Linux/macOS
copy .env.example .env  # Windows
```

Ouvrir `.env` et renseigner les clés si nécessaires :

```env
# Requis pour l'évaluation RAGAS (LLM juge) — laisser vide pour Ollama local
OPENAI_API_KEY=sk-...

# Optionnel
ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Démarrer Ollama et télécharger les modèles LLM

```bash
# Dans un terminal séparé — laisser tourner en arrière-plan
ollama serve

# Télécharger le modèle principal (une seule fois, ~4 Go)
ollama pull mistral:7b-instruct

# Modèles optionnels
ollama pull llama3:8b-instruct
ollama pull phi3:mini
```

---

## Structure du projet

```
projet_rag/
├── .env.example                    # Template de configuration
├── .venv/                          # Environnement virtuel (non versionné)
├── app.py                          # Interface web Flask
├── config.py                       # Configuration centralisée
├── requirements.txt
├── run_all.py                      # Lanceur en ligne de commande
├── generate_corpus.py              # Générateur du corpus (Phase 0)
│
├── templates/
│   └── index.html                  # Interface web (servi par app.py)
│
├── data/
│   ├── raw/                        # 32 documents .txt par catégorie
│   │   ├── architecture/           # 5GC, AMF, SMF/UPF, Slicing, HO, NSA/SA
│   │   ├── radio/                  # OFDM, MIMO, Fréquences, Codage
│   │   ├── protocols/              # NAS, 3GPP, QoS, PFCP
│   │   ├── security/               # 5G-AKA, Menaces
│   │   ├── edge_iot/               # MEC, NB-IoT, V2X
│   │   ├── private_5g/             # Réseaux privés, Industrie 4.0
│   │   ├── operations/             # KPIs, O-RAN
│   │   ├── future/                 # 6G, AI/ML dans 5G
│   │   ├── regional/               # Déploiement Afrique/Sénégal
│   │   └── synthetic/              # Docs experts complémentaires
│   ├── processed/
│   │   └── chunks/chunks.json      # 107 chunks avec métadonnées
│   └── finetuning_dataset.json     # 15 paires Q/A pour le fine-tuning
│
├── embeddings/
│   ├── faiss_index/                # Index FAISS persisté (faiss.index + chunks_meta.json)
│   └── chroma_db/                  # ChromaDB pour LangChain
│
├── models/
│   └── finetuned/                  # Modèles fine-tunés (après Phase 6)
│
├── preprocessing/
│   └── chunker.py                  # Phase 1
│
├── approaches/
│   ├── 01_no_rag/no_rag.py         # Phase 2
│   ├── 03_reranking/reranker_rag.py  # Phase 4
│   ├── 04_hybrid_search/hybrid_rag.py # Phase 5
│   ├── 05_finetuning/
│   │   ├── generate_dataset.py
│   │   └── finetune_qlora.py       # Phase 6 — GPU requis
│   └── 06_finetuning_rag/ft_rag.py # Phase 7 — GPU requis
│
├── from_scratch/
│   └── simple_rag_scratch.py       # Phase 3 — FAISS natif
│
├── with_frameworks/
│   ├── simple_rag_langchain.py     # Phase 3 — LangChain + ChromaDB
│   └── simple_rag_llamaindex.py    # Phase 3 — LlamaIndex
│
└── evaluation/
    ├── qa_dataset.py               # 15 questions test avec ground truth
    ├── evaluate_all.py             # Phase 8 — Scores RAGAS
    └── results/                    # CSV et JSON des résultats
```

---

## Interface web (recommandée)

L'interface web permet de tester toutes les approches de façon interactive depuis un navigateur.

### Lancer l'interface

```bash
# S'assurer qu'Ollama tourne (terminal séparé)
ollama serve

# Activer le venv et lancer Flask
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS

python app.py
```

Puis ouvrir **http://localhost:5000** dans le navigateur.

### Fonctionnalités

- **Sélection de l'approche** via des boutons : Sans RAG, RAG Simple, Reranking, Hybrid Search
- **Sélection du modèle LLM** : mistral:7b-instruct, llama3:8b-instruct, phi3:mini
- **10 questions prédéfinies** issues du dataset d'évaluation, ou saisie libre
- **Chargement asynchrone** : le modèle se charge en arrière-plan, le bouton s'active automatiquement quand c'est prêt
- **Visualisation des chunks** récupérés avec leurs scores (FAISS, Rerank, RRF selon l'approche)
- Les modèles chargés restent **en cache mémoire** — les requêtes suivantes sont instantanées

> **Première requête** : le chargement du modèle d'embeddings prend 30 à 60 secondes. Un indicateur de chargement s'affiche automatiquement.

---

## Utilisation en ligne de commande

### Lancer une phase spécifique

```bash
# Phase 1 — Preprocessing (génère chunks.json)
python run_all.py --phase 1

# Phase 2 — Baseline sans RAG
python run_all.py --phase 2

# Phase 3 — RAG Simple (construit et sauvegarde l'index FAISS)
python run_all.py --phase 3

# Phase 4 — Reranking (charge l'index FAISS existant)
python run_all.py --phase 4

# Phase 5 — Hybrid Search
python run_all.py --phase 5

# Phase 6 — Générer le dataset de fine-tuning
python run_all.py --phase 6

# Phase 8 — Évaluation RAGAS comparative
python run_all.py --phase 8

# Toutes les phases sans GPU (1 à 6)
python run_all.py
```

### Lancer directement un script d'approche

```bash
python from_scratch/simple_rag_scratch.py
python approaches/03_reranking/reranker_rag.py
python approaches/04_hybrid_search/hybrid_rag.py
```

---

## Fine-tuning (Phases 6 et 7) — GPU requis

Le fine-tuning QLoRA nécessite un GPU avec ≥ 8 Go de VRAM.  
**Sans GPU local, utilisez Google Colab (T4 gratuit) ou Kaggle (P100).**

```bash
# Étape 1 — Générer le dataset (CPU, rapide)
python approaches/05_finetuning/generate_dataset.py

# Étape 2 — Lancer le fine-tuning (GPU uniquement)
python approaches/05_finetuning/finetune_qlora.py
```

Le modèle est sauvegardé dans `models/finetuned/mistral-5g-fr/`.

---

## Évaluation RAGAS (Phase 8)

RAGAS évalue automatiquement chaque approche sur 4 métriques :

| Métrique | Description |
|----------|-------------|
| `faithfulness` | La réponse est-elle fidèle aux chunks récupérés ? |
| `answer_relevancy` | La réponse répond-elle à la question posée ? |
| `context_recall` | Les bons chunks ont-ils été récupérés ? |
| `context_precision` | Les chunks récupérés sont-ils tous pertinents ? |

RAGAS utilise GPT-4 comme juge par défaut (`OPENAI_API_KEY` requis).  
Pour utiliser un LLM local Ollama comme juge (sans frais) :

```python
# Dans evaluate_all.py, ajouter avant evaluate()
from langchain_community.llms import Ollama
from ragas.llms import LangchainLLMWrapper

ragas_llm = LangchainLLMWrapper(Ollama(model="mistral:7b-instruct"))
faithfulness.llm = ragas_llm
answer_relevancy.llm = ragas_llm
```

Les résultats sont sauvegardés dans `evaluation/results/comparison.csv`.

---

## Questions de test (Gold Standard)

Le dataset `evaluation/qa_dataset.py` contient 15 questions en français avec ground truth :

1. Quelles sont les principales fonctions réseau du cœur 5G (5GC) ?
2. Comment l'authentification 5G-AKA protège-t-elle l'identité de l'abonné ?
3. Quelle est la latence cible du plan utilisateur en URLLC ?
4. Qu'est-ce que le S-NSSAI et comment identifie-t-il un slice réseau ?
5. Quelle est la différence entre NSA et SA dans le déploiement 5G ?
6. Comment le MEC réduit-il la latence dans les applications 5G ?
7. Quels sont les avantages du Massive MIMO en 5G ?
8. Quel est le rôle du RIC dans l'architecture O-RAN ?
9. Que sont le NB-IoT et l'eMTC, et pour quels cas d'usage ?
10. Quelles sont les ambitions de la 6G selon l'ITU-R IMT-2030 ?
11. Expliquez le protocole PFCP entre SMF et UPF.
12. Quelles sont les bandes de fréquences utilisées pour la 5G NR ?
13. Comment fonctionne le Handover Conditionnel (CHO) en 5G ?
14. Quel est l'état du déploiement 5G en Afrique et au Sénégal ?
15. Quels sont les 5QI et valeurs typiques pour URLLC ?

---

## Résultats attendus

| Approche | Faithfulness | Answer Rel. | Context Rec. | Context Prec. | Moy. |
|----------|:-----------:|:-----------:|:------------:|:-------------:|:----:|
| No RAG | 0.45 | 0.52 | — | — | ~0.48 |
| Simple RAG | 0.72 | 0.68 | 0.65 | 0.70 | ~0.69 |
| Reranking | 0.79 | 0.74 | 0.72 | 0.81 | ~0.77 |
| Hybrid Search | 0.81 | 0.76 | 0.75 | 0.83 | ~0.79 |
| Fine-tuning | 0.68 | 0.78 | — | — | ~0.73 |
| **FT + RAG** | **0.87** | **0.85** | **0.80** | **0.86** | **~0.85** |

*(Valeurs indicatives — les scores réels dépendent du modèle et du corpus.)*

---

## Points d'attention

- **Embeddings E5** : Le modèle `intfloat/multilingual-e5-large` exige le préfixe `"query: "` pour les requêtes et `"passage: "` pour les passages. Ce préfixe est appliqué automatiquement.

- **Index FAISS persistant** : Construit à la Phase 3 et sauvegardé dans `embeddings/faiss_index/`. Les phases suivantes (4, 5) et l'interface web rechargent l'index existant sans recalcul (~1 seconde).

- **Chargement des modèles** : Le premier chargement télécharge les modèles HuggingFace (~2 Go pour E5-large). Les exécutions suivantes utilisent le cache local.

- **Prompt en français** : Le `SYSTEM_PROMPT_FR` dans `config.py` force explicitement les réponses en français, même si le contexte récupéré est en anglais.

- **Dépendance Ollama** : Ollama doit être démarré (`ollama serve`) avant d'exécuter toute approche LLM. Vérifier avec `ollama list` que `mistral:7b-instruct` est disponible.
