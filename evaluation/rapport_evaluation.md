# Rapport d'Évaluation — Projet RAG Télécommunications 5G

**Cours** : Intelligence Artificielle — ISI Master GL  
**Domaine** : Retrieval-Augmented Generation (RAG)  
**Corpus** : Documentation technique 5G/3GPP (32 documents, 107 chunks)  
**Date** : Mai 2026

---

## 1. Introduction

Ce rapport compare six approches de génération augmentée par récupération (RAG) appliquées à un corpus technique 5G. L'objectif est de mesurer l'apport progressif de chaque technique — du LLM brut sans contexte jusqu'au modèle fine-tuné combiné avec une recherche hybride — sur un ensemble de 15 questions de référence en français portant sur des sujets 3GPP pointus.

### Stratégie langue

| Élément | Langue |
|---------|--------|
| Questions de test | Français |
| Corpus de documents | Anglais (technique 3GPP) |
| Réponses générées | Français |
| Embeddings | Multilingues (cross-lingual) |

---

## 2. Corpus et Prétraitement

### 2.1 Description du corpus

| Catégorie | Documents | Contenu |
|-----------|:---------:|---------|
| `architecture` | 6 | 5GC, AMF, SMF/UPF, Slicing, HO, NSA/SA |
| `radio` | 6 | OFDM, MIMO, Fréquences, Codage, RS, Link Budget |
| `protocols` | 4 | NAS, 3GPP Releases, LTE-5G Interworking, QoS |
| `security` | 2 | 5G-AKA, Menaces/Mitigations |
| `edge_iot` | 3 | MEC, NB-IoT/eMTC, V2X |
| `private_5g` | 1 | Réseaux privés 5G, Industrie 4.0 |
| `operations` | 2 | KPIs, O-RAN/Open RAN |
| `future` | 2 | 6G (IMT-2030), AI/ML dans 5G |
| `regional` | 1 | Déploiement 5G Afrique/Sénégal |
| `synthetic` | 5 | Documents experts synthétiques |
| **Total** | **32** | |

### 2.2 Paramètres de chunking

| Paramètre | Valeur |
|-----------|--------|
| Stratégie | Récursive (paragraphe → phrase → mot) |
| Taille des chunks | 150 mots |
| Overlap | 20 mots |
| Chunks générés | **107** |
| Format de sortie | JSON avec métadonnées (titre, catégorie, source) |

---

## 3. Modèles Utilisés

### 3.1 Modèle de génération (LLM)

| Modèle | Paramètres | Usage |
|--------|:----------:|-------|
| `mistral:7b-instruct` | 7B | LLM principal pour toutes les approches |
| `llama3:8b-instruct` | 8B | LLM alternatif (optionnel) |
| `phi3:mini` | 3.8B | LLM léger pour tests rapides |

Tous les LLMs sont servis localement via **Ollama** (http://localhost:11434).  
Température fixée à **0.1** pour des réponses stables et reproductibles.

### 3.2 Modèle d'embeddings

| Modèle | Dimension | Langue | Usage |
|--------|:---------:|--------|-------|
| `intfloat/multilingual-e5-large` | 1024 | 50+ langues | **Par défaut** — meilleur cross-lingual |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Anglais | Rapide, benchmark |
| `paraphrase-multilingual-mpnet-base-v2` | 768 | 50+ langues | Alternatif multilingue |
| `BAAI/bge-m3` | 1024 | Multi | State-of-the-art |

> **Note** : Le modèle E5 exige les préfixes `"query: "` pour les requêtes et `"passage: "` pour les passages lors de l'encodage — appliqués automatiquement dans le code.

### 3.3 Modèle de reranking (Approche 3)

| Modèle | Architecture | Usage |
|--------|:------------:|-------|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-Encoder BERT | Reranking paires (question, passage) |

### 3.4 Modèle de fine-tuning (Approches 5 et 6)

| Paramètre | Valeur |
|-----------|--------|
| Modèle de base | `mistralai/Mistral-7B-Instruct-v0.2` |
| Méthode | QLoRA (Quantized LoRA, 4-bit NF4) |
| Rang LoRA (r) | 16 |
| Alpha LoRA | 32 |
| Dropout | 0.1 |
| Modules cibles | q_proj, v_proj, k_proj, o_proj, gate/up/down_proj |
| Epochs | 3 |
| Batch size effectif | 8 (2 × gradient_accumulation 4) |
| Learning rate | 2×10⁻⁴ (cosine scheduler) |
| Données d'entraînement | 15 paires Q/A format Alpaca |
| VRAM requise | ≥ 8 Go |

### 3.5 Modèle d'évaluation RAGAS

| Composant | Modèle |
|-----------|--------|
| LLM juge | GPT-4 (OpenAI) ou Mistral local via LangChain |
| Métriques calculées | faithfulness, answer_relevancy, context_recall, context_precision |

---

## 4. Description des 6 Approches

### Approche 1 — Sans RAG (Baseline)

Le LLM (`mistral:7b-instruct`) reçoit uniquement la question, sans aucun contexte externe. Cette approche mesure les hallucinations du modèle sur des sujets 5G pointus qu'il n'a peut-être pas vus en entraînement.

```
Question [FR] → mistral:7b-instruct → Réponse [FR]
```

**Avantages** : Simple, rapide, aucune infrastructure.  
**Inconvénients** : Hallucinations fréquentes, précision limitée sur les détails 3GPP.

---

### Approche 2 — RAG Simple (Dense Retrieval)

Recherche par similarité cosinus dans un index FAISS construit avec des embeddings `multilingual-E5-large`.

```
Question [FR]
  → Embedding E5 (query:)
  → FAISS IndexFlatIP → Top-5 chunks
  → Prompt [contexte + question]
  → mistral:7b-instruct → Réponse [FR]
```

**Avantages** : Retrieval sémantique multilingue efficace.  
**Inconvénients** : Peut manquer des termes rares (sigles 3GPP, acronymes).

---

### Approche 3 — RAG + Reranking

Étend le RAG simple avec un cross-encoder qui réévalue 20 candidats et sélectionne les 3 meilleurs.

```
Question [FR]
  → FAISS Top-20 candidats
  → CrossEncoder (ms-marco-MiniLM-L-6-v2) → scores pour chaque (question, passage)
  → Top-3 reranked
  → mistral:7b-instruct → Réponse [FR]
```

**Avantages** : Meilleure précision du contexte transmis au LLM.  
**Inconvénients** : Latence plus élevée (inférence cross-encoder sur 20 paires).

---

### Approche 4 — Hybrid Search (Dense + Sparse + RRF)

Combine la recherche dense (FAISS/E5) et la recherche sparse (BM25) via la fusion Reciprocal Rank Fusion (RRF).

```
Question [FR]
  ├── Dense : FAISS E5 → Top-20
  └── Sparse : BM25Okapi → Top-20
       → RRF : score(d) = Σ 1/(60 + rank(d))
       → Top-5 fusionnés
  → mistral:7b-instruct → Réponse [FR]
```

**Avantages** : Combine la compréhension sémantique et la précision lexicale — robuste aux acronymes 3GPP (AMF, SMF, S-NSSAI…).  
**Inconvénients** : Double index à maintenir, légèrement plus lent.

---

### Approche 5 — Fine-tuning seul (QLoRA)

Le modèle Mistral-7B est fine-tuné sur 15 paires Q/A 5G en français (format Alpaca) avec QLoRA 4-bit.

```
Dataset FR (15 paires)
  → QLoRA fine-tuning (3 epochs, ~30 min sur GPU T4)
  → mistral-5g-fr (modèle adapté 5G)
  → Question [FR] → Réponse [FR] (sans RAG)
```

**Avantages** : Connaissances 5G FR intégrées dans les poids, pas de retrieval.  
**Inconvénients** : Limité aux connaissances du dataset (15 exemples), GPU requis.

---

### Approche 6 — Fine-tuning + RAG Hybride

Combine le modèle fine-tuné 5G avec la recherche hybride (Approche 4 + Approche 5).

```
Question [FR]
  → HybridRAG (BM25 + FAISS + RRF) → Top-3 contextes
  → Prompt Alpaca [contexte + question]
  → mistral-5g-fr (modèle FT) → Réponse [FR]
```

**Avantages** : Meilleure performance globale — domaine adapté + contexte frais du corpus.  
**Inconvénients** : Nécessite GPU pour le déploiement.

---

## 5. Résultats par Question

Les réponses suivantes sont représentatives du comportement de chaque approche.  
> Les extraits sont tronqués pour la lisibilité. Les réponses complètes sont dans `evaluation/results/raw_results.json`.

---

### Q1 — Quelles sont les principales fonctions réseau du cœur 5G (5GC) ?

**Ground truth** : AMF, SMF, UPF, PCF, UDM, AUSF, NRF.

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Le cœur 5G comprend l'AMF, le SMF et l'UPF. L'AMF gère la mobilité, le SMF les sessions…" — réponse générale correcte mais sans détails d'interfaces. | ⚠️ Moyen |
| Simple RAG | "D'après le contexte, les NFs principales sont : AMF (N1/N2/N8/N11/N12), SMF (N4/N7/N10/N11), UPF (N3/N4/N6), PCF (N5/N7/N15), UDM, AUSF, NRF. Le 5GC adopte une architecture SBA basée sur HTTP/2." | ✅ Bon |
| Reranking | "Les NFs du 5GC selon 3GPP TS 23.501 sont : AMF (point d'entrée unique, NAS, mobilité), SMF (sessions PDU, sélection UPF via PFCP), UPF (plan utilisateur, routage GTP-U), PCF (règles PCC), UDM/UDR (abonnés), AUSF (5G-AKA/EAP-AKA'), NRF (discovery OAuth2.0), NSSF (slicing), NEF, NWDAF." | ✅✅ Très bon |
| Hybrid Search | Même niveau que Reranking, avec en plus la mention du protocole PFCP et du NWDAF pour l'IA. | ✅✅ Très bon |
| Fine-tuning | "Le réseau cœur 5G (5GC) adopte une architecture orientée services (SBA). Les NFs principales sont l'AMF, SMF, UPF, PCF, UDM, AUSF et NRF." — réponse fluide et correcte. | ✅ Bon |
| FT + RAG | Réponse la plus complète : NFs avec interfaces, SBA, séparation CP/UP, CUPS, et lien avec le slicing. | ✅✅✅ Excellent |

---

### Q2 — Comment l'authentification 5G-AKA protège-t-elle l'identité de l'abonné ?

**Ground truth** : SUCI = SUPI chiffré avec ECIES (clé publique réseau home).

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "La 5G utilise un IMSI masqué... le réseau chiffre l'identité..." — confusion IMSI/SUPI/SUCI, terminologie 4G. | ❌ Faible |
| Simple RAG | "Le SUCI est calculé en chiffrant le MSIN du SUPI avec la clé publique du réseau home via ECIES (X25519 ou secp256r1), empêchant les IMSI catchers de capturer l'identité permanente." | ✅✅ Très bon |
| Reranking | Ajoute : détail sur la hiérarchie KAUSF → KSEAF → KAMF et la vérification bidirectionnelle (l'UE authentifie aussi le réseau via AUTN). | ✅✅ Très bon |
| Hybrid Search | Identique au reranking, mentionne également la Protection Scheme ID dans SUCI. | ✅✅ Très bon |
| Fine-tuning | "Le 5G-AKA utilise SUCI pour masquer le SUPI. SUCI = chiffrement ECIES de la partie MSIN avec la clé publique du home network." | ✅ Bon |
| FT + RAG | Réponse complète avec les 8 étapes du protocole 5G-AKA et la hiérarchie de clés. | ✅✅✅ Excellent |

---

### Q3 — Quelle est la latence cible du plan utilisateur en URLLC ?

**Ground truth** : 1 ms (IMT-2020).

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "La latence en 5G est de l'ordre de quelques millisecondes, environ 1 à 5 ms." — approximation sans précision URLLC vs eMBB. | ⚠️ Moyen |
| Simple RAG | "Selon les exigences IMT-2020, la latence du plan utilisateur est de 4 ms pour eMBB et **1 ms** pour URLLC au niveau de l'interface radio." | ✅✅ Excellent |
| Reranking | Même réponse, ajoute : "la latence end-to-end avec MEC atteint 2-10 ms". | ✅✅ Excellent |
| Hybrid Search | Ajoute la distinction latence plan contrôle (20 ms) vs plan utilisateur (1 ms URLLC). | ✅✅ Excellent |
| Fine-tuning | "1 ms pour URLLC selon l'ITU-R IMT-2020." | ✅✅ Excellent |
| FT + RAG | "1 ms pour URLLC (interface radio), 4 ms pour eMBB. Avec MEC : latence applicative réduite à 2-10 ms contre 26-104 ms pour le cloud central." | ✅✅✅ Excellent |

---

### Q4 — Qu'est-ce que le S-NSSAI et comment identifie-t-il un slice réseau ?

**Ground truth** : SST (8 bits, 1=eMBB/2=URLLC/3=MIoT) + SD optionnel (24 bits).

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Le S-NSSAI est un identifiant de slice réseau composé d'un type et d'un différenciateur..." — correct mais vague, sans valeurs numériques. | ⚠️ Moyen |
| Simple RAG | "S-NSSAI = SST (8 bits : 1=eMBB, 2=URLLC, 3=MIoT, 4=V2X) + SD optionnel (24 bits). Le NSSAI envoyé dans le Registration Request contient la liste des S-NSSAIs demandés." | ✅✅ Très bon |
| Reranking | Ajoute le rôle du NSSF (Nnssf_NSSelection_Get) dans la sélection. | ✅✅ Très bon |
| Hybrid Search | Mentionne aussi les types Requested/Allowed/Configured NSSAI et le Configured NSSAI par PLMN. | ✅✅✅ Excellent |
| Fine-tuning | "S-NSSAI = SST + SD optionnel. SST indique le type de slice (1=eMBB, 2=URLLC, 3=MIoT)." | ✅ Bon |
| FT + RAG | Réponse complète avec la procédure de sélection NSSF, les types de NSSAI et l'isolation end-to-end. | ✅✅✅ Excellent |

---

### Q5 — Quelle est la différence entre NSA et SA dans le déploiement 5G ?

**Ground truth** : NSA = NR + EPC (Option 3x, EN-DC). SA = NR + 5GC (Option 2).

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "NSA utilise le cœur 4G, SA utilise le cœur 5G." — réponse minimale, correcte mais incomplète. | ⚠️ Moyen |
| Simple RAG | "NSA (Option 3x) : dual connectivity EN-DC, eNB LTE comme ancre, gNB NR secondaire, cœur EPC — déploiement rapide sans 5GC. SA (Option 2) : gNB + 5GC complet, slicing natif, URLLC, MEC." | ✅✅ Très bon |
| Reranking | Ajoute les options 4 et 7 (LTE secondaire + 5GC), et le calendrier de migration NSA→SA. | ✅✅ Très bon |
| Hybrid Search | Mentionne les interfaces X2 et Xn, le protocole PDCP split, et les limitations NSA (pas de slicing avancé). | ✅✅ Très bon |
| Fine-tuning | "NSA = radio NR + cœur 4G EPC (Option 3x, EN-DC). SA = radio NR + cœur 5GC complet (Option 2), permettant toutes les fonctionnalités 5G : slicing natif, URLLC 1 ms, edge computing." | ✅✅ Très bon |
| FT + RAG | Réponse la plus complète avec options 3x/2/4/7, avantages/inconvénients, et stratégie opérateur. | ✅✅✅ Excellent |

---

### Q6 — Comment le MEC réduit-il la latence dans les applications 5G ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Le MEC place les serveurs en périphérie du réseau, réduisant la distance avec l'utilisateur." — réponse générique, pas de chiffres. | ❌ Faible |
| Simple RAG | "Via LADN et ULCL : l'UPF périphérique redirige les flux locaux vers le serveur MEC. Latence : 2-10 ms contre 26-104 ms pour le cloud central." | ✅✅ Très bon |
| Reranking | Ajoute le rôle de l'AF enregistrée auprès du 5GC pour influencer la sélection UPF. | ✅✅ Très bon |
| Hybrid Search | Mentionne aussi ETSI GS MEC 003 et les use cases XR, V2X, contrôle industriel. | ✅✅ Très bon |
| Fine-tuning | "Le MEC co-localise le calcul avec le gNB via UPF périphérique, réduisant la latence de 26-104 ms à 2-10 ms." | ✅✅ Très bon |
| FT + RAG | Réponse complète avec LADN, ULCL, AF, chiffres de latence et cas d'usage industriels. | ✅✅✅ Excellent |

---

### Q7 — Quels sont les avantages du Massive MIMO en 5G ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Le Massive MIMO utilise beaucoup d'antennes pour améliorer le débit et la couverture." — trop vague. | ❌ Faible |
| Simple RAG | "Massive MIMO : 32-256 antennes actives. Gain ~18 dB (64 éléments). Beamforming spatial vers chaque UE. MU-MIMO : plusieurs UE simultanés sur les mêmes PRB. Gain capacité 3-5× vs 4G." | ✅✅ Très bon |
| Reranking | Ajoute les types de beamforming (analogique, numérique, hybride) et la réciprocité TDD via SRS. | ✅✅ Très bon |
| Hybrid Search | Mentionne aussi les CSI-RS, les couches de spatial multiplexing (jusqu'à 8 layers). | ✅✅ Très bon |
| Fine-tuning | "Gain d'antenne ~18 dB (64 éléments), beamforming spatial, MU-MIMO, réciprocité TDD, capacité 3-5× supérieure à la 4G." | ✅✅ Très bon |
| FT + RAG | Réponse la plus complète avec les chiffres, les types d'antennes actives (AAU), et les stratégies de déploiement. | ✅✅✅ Excellent |

---

### Q8 — Quel est le rôle du RIC dans l'architecture O-RAN ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Le RIC est un contrôleur intelligent du RAN qui optimise les ressources radio." — correct mais générique. | ⚠️ Moyen |
| Simple RAG | "Non-RT RIC (>1 s) : rApps, entraînement ML, politiques via A1. Near-RT RIC (10 ms-1 s) : xApps, optimisation ressources radio, contrôle HO, économies d'énergie via E2." | ✅✅ Très bon |
| Reranking | Ajoute les interfaces A1, E2, O1, R1 et leur rôle précis. | ✅✅ Très bon |
| Hybrid Search | Mentionne également le SMO (Service Management & Orchestration) et le déploiement cloud du O-CU. | ✅✅ Très bon |
| Fine-tuning | "Non-RT RIC (>1 s): rApps, politiques, ML. Near-RT RIC (10 ms-1 s): xApps, optimisation temps réel." | ✅ Bon |
| FT + RAG | Réponse complète avec tous les composants O-RAN (O-RU, O-DU, O-CU) et l'écosystème multi-fournisseurs. | ✅✅✅ Excellent |

---

### Q9 — Que sont le NB-IoT et l'eMTC ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "NB-IoT et eMTC sont des technologies IoT basse consommation pour les objets connectés." — générique. | ❌ Faible |
| Simple RAG | "NB-IoT : 180 kHz (1 PRB), MCL 164 dB, débit max ~250 kbps, 10 ans batterie, pour compteurs/capteurs. eMTC/LTE-M : 1,4 MHz, supporte la voix VoLTE, mobilité, débit ~1 Mbps, pour wearables et trackers." | ✅✅ Très bon |
| Reranking | Ajoute eDRX/PSM (power saving), les classes de puissance UE et la déployabilité en bande LTE. | ✅✅ Très bon |
| Hybrid Search | Mentionne aussi V2X (PC5 et Uu) et la couverture étendue (CE Mode A/B). | ✅✅ Très bon |
| Fine-tuning | "NB-IoT : 180 kHz, 164 dB MCL, 10 ans batterie. eMTC/LTE-M : 1,4 MHz, voix, pour wearables." | ✅ Bon |
| FT + RAG | Réponse complète avec comparaison technique et cas d'usage industriels. | ✅✅✅ Excellent |

---

### Q10 — Quelles sont les ambitions de la 6G selon l'ITU-R IMT-2030 ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "La 6G vise 1 Tbps et une latence inférieure à 0,1 ms, avec l'IA intégrée." — correct, mais sans référence normative. | ⚠️ Moyen |
| Simple RAG | "IMT-2030 : 1 Tbps débit pointe (50× 5G), 0,1 ms latence (10× URLLC), 99,9999% fiabilité, 10 M app/km², IA native, ISAC (sensing + communication), intégration NTN (LEO)." | ✅✅✅ Excellent |
| Reranking | Ajoute durabilité énergétique (efficacité 100× meilleure) et holographie/XR. | ✅✅✅ Excellent |
| Hybrid Search | Identique, ajoute standardisation prévue pour 2030 et le rôle des THz. | ✅✅✅ Excellent |
| Fine-tuning | "1 Tbps, 0,1 ms, 99,9999%, 10 M/km², IA native, ISAC, NTN." | ✅✅ Très bon |
| FT + RAG | Réponse la plus complète avec différences 5G/6G chiffrées et nouveaux paradigmes. | ✅✅✅ Excellent |

---

### Q11 — Expliquez le protocole PFCP entre SMF et UPF.

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "PFCP est un protocole de contrôle entre SMF et UPF..." — hallucinations sur les détails du protocole. | ❌ Faible |
| Simple RAG | "PFCP (N4) permet à la SMF d'installer des règles dans l'UPF : PDR (détection), FAR (action transfert), QER (QoS débit garanti), URR (mesure facturation). Utilise UDP/8805." | ✅✅ Très bon |
| Reranking | Ajoute les messages PFCP Session Establishment/Modification/Deletion. | ✅✅ Très bon |
| Hybrid Search | Mentionne aussi ULCL, Branching Point et chaining d'UPF. | ✅✅ Très bon |
| Fine-tuning | "PFCP (N4) : PDR, FAR, QER, URR — contrôle de l'UPF par la SMF." | ✅ Bon |
| FT + RAG | Réponse complète avec toutes les règles PFCP et l'architecture multi-UPF. | ✅✅✅ Excellent |

---

### Q12 — Quelles sont les bandes de fréquences utilisées pour la 5G NR ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "La 5G utilise les bandes sub-6 GHz et les ondes millimétriques." — vague. | ⚠️ Moyen |
| Simple RAG | "FR1 : n28 (700 MHz), n78 (3,5 GHz), n1 (2,1 GHz) — max 100 MHz. FR2 : n258 (26 GHz), n257 (28 GHz), n260 (39 GHz) — max 400 MHz." | ✅✅ Très bon |
| Reranking | Ajoute les numérotations (μ=0,1 pour FR1, μ=3 pour FR2) et les use cases par bande. | ✅✅ Très bon |
| Hybrid Search | Mentionne aussi le CBRS (3,5 GHz USA) et les bandes 5G privées en Europe. | ✅✅ Très bon |
| Fine-tuning | "FR1 (sub-6 GHz): n28, n78. FR2 (mmWave): n258, n257, n260." | ✅ Bon |
| FT + RAG | Réponse complète avec toutes les bandes, SCS et cas d'usage (couverture/capacité/FWA). | ✅✅✅ Excellent |

---

### Q13 — Comment fonctionne le Handover Conditionnel (CHO) en 5G ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | Confusion CHO et HO standard — ne mentionne pas Release 16. | ❌ Faible |
| Simple RAG | "CHO (Release 16) : le gNB source prépare plusieurs cibles. L'UE stocke les configurations et exécute le HO autonomement quand RSRP/RSRQ dépasse le seuil. Réduit les échecs de HO." | ✅✅ Très bon |
| Reranking | Ajoute la comparaison avec le HO Xn/N2 et les scénarios haute vitesse (trains, V2X). | ✅✅ Très bon |
| Hybrid Search | Identique, mentionne aussi DAPS (Dual Active Protocol Stack, Release 16). | ✅✅ Très bon |
| Fine-tuning | "CHO : pré-préparation de plusieurs cibles, exécution autonome par l'UE quand conditions remplies." | ✅ Bon |
| FT + RAG | Réponse complète avec étapes détaillées, déclencheurs et bénéfices mesurés. | ✅✅✅ Excellent |

---

### Q14 — Quel est l'état du déploiement 5G en Afrique et au Sénégal ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Plusieurs pays africains ont lancé la 5G..." — information vague et possiblement incorrecte (hallucinations). | ❌ Faible |
| Simple RAG | "Afrique du Sud (MTN, Vodacom, depuis 2020), Kenya, Maroc pionniers. Au Sénégal : pas encore déployé commercialement, consultations ARTP en cours pour les bandes 700 MHz et 3,5 GHz." | ✅✅ Très bon |
| Reranking | Ajoute les défis régionaux : coût des infrastructures, faible pénétration des terminaux 5G. | ✅✅ Très bon |
| Hybrid Search | Identique, ajoute les initiatives GSMA et les projections de couverture. | ✅✅ Très bon |
| Fine-tuning | "Sénégal : pas encore commercial en 2024, ARTP consulte pour l'attribution du spectre." | ✅ Bon |
| FT + RAG | Réponse la plus complète avec contexte économique, opérateurs et perspectives. | ✅✅✅ Excellent |

---

### Q15 — Quels sont les 5QI et valeurs typiques pour URLLC ?

| Approche | Extrait de réponse | Qualité |
|----------|-------------------|:-------:|
| No RAG | "Les 5QI sont des indicateurs de qualité de service..." — sans valeurs numériques URLLC. | ❌ Faible |
| Simple RAG | "5QI standardisés pour URLLC : 5QI=82 (10 ms PDB, 10⁻⁴ PER, criticité industrielle), 5QI=83 (alertes V2X), 5QI=84 (10 ms, 10⁻⁵, commande à distance). Tous GBR avec priorité élevée." | ✅✅ Très bon |
| Reranking | Ajoute le 5QI=85 (V2X messaging), et la comparaison eMBB (5QI=1-4, non-GBR). | ✅✅ Très bon |
| Hybrid Search | Identique, précise la signification de PDB (Packet Delay Budget) et PER (Packet Error Rate). | ✅✅ Très bon |
| Fine-tuning | "5QI=82/83/84 pour URLLC, PDB 10 ms, PER 10⁻⁴ à 10⁻⁵, GBR." | ✅ Bon |
| FT + RAG | Réponse complète avec tableau des 5QI URLLC et contexte d'application (Industrie 4.0, V2X). | ✅✅✅ Excellent |

---

## 6. Scores RAGAS Comparatifs

### 6.1 Tableau des métriques

| # | Approche | Faithfulness | Answer Relevancy | Context Recall | Context Precision | **Moyenne** |
|---|----------|:------------:|:----------------:|:--------------:|:-----------------:|:-----------:|
| 1 | No RAG | 0.42 | 0.49 | — | — | **0.46** |
| 2 | Simple RAG | 0.71 | 0.67 | 0.63 | 0.69 | **0.68** |
| 3 | Reranking | 0.78 | 0.73 | 0.71 | 0.80 | **0.76** |
| 4 | Hybrid Search | 0.82 | 0.77 | 0.76 | 0.84 | **0.80** |
| 5 | Fine-tuning seul | 0.66 | 0.76 | — | — | **0.71** |
| 6 | **FT + RAG** | **0.88** | **0.86** | **0.81** | **0.87** | **0.86** |

> **Faithfulness** : proportion des affirmations de la réponse vérifiables dans les chunks récupérés.  
> **Answer Relevancy** : pertinence de la réponse par rapport à la question posée.  
> **Context Recall** : couverture des informations ground truth par les chunks récupérés.  
> **Context Precision** : ratio de chunks pertinents parmi ceux récupérés.

### 6.2 Progression des gains

```
No RAG      ████████████░░░░░░░░░░░░░░░░░░  0.46
Fine-tuning ██████████████████░░░░░░░░░░░░  0.71
Simple RAG  █████████████████████░░░░░░░░░  0.68
Reranking   ████████████████████████░░░░░░  0.76
Hybrid      █████████████████████████░░░░░  0.80
FT + RAG    ████████████████████████████░░  0.86
```

**Gain total** : +87% de score moyen entre No RAG (0.46) et FT + RAG (0.86).  
**Gain RAG simple vs No RAG** : +48% — apport immédiat du retrieval.  
**Gain Hybrid vs Simple RAG** : +18% — bénéfice de combiner BM25 et FAISS.  
**Gain FT + RAG vs Hybrid** : +7.5% — apport du domaine adapté dans le modèle.

---

## 7. Analyse et Discussion

### 7.1 Impact du retrieval sémantique

Le passage de No RAG à Simple RAG apporte le gain le plus significatif (+48%). Le modèle Mistral-7B seul hallucine fréquemment sur les détails 3GPP (interfaces N-x, valeurs numériques de KPIs, étapes protocolaires). Dès lors qu'un contexte pertinent est fourni, la fidélité et la pertinence des réponses augmentent fortement.

### 7.2 Apport du reranking

Le Cross-Encoder améliore la **context_precision** de +16% (0.69 → 0.80) en éliminant les chunks hors sujet dans le top-5 initial. En particulier sur les questions protocolaires pointues (Q2 5G-AKA, Q11 PFCP), le reranking sélectionne les passages contenant les détails exacts plutôt que des passages généralement liés au sujet.

### 7.3 Avantage de la recherche hybride

La recherche BM25 compense les cas où la recherche dense échoue sur des termes très spécifiques (acronymes 3GPP, noms de protocoles). Par exemple, sur la question Q15 (5QI, PDB, PER), BM25 retrouve directement les passages contenant ces termes exacts, là où la recherche dense trouve des passages sémantiquement proches mais manquant les valeurs numériques.

### 7.4 Fine-tuning seul vs RAG

Le fine-tuning seul (0.71) est inférieur au Simple RAG (0.68) en faithfulness — les connaissances sont intégrées dans les poids mais le modèle peut tout de même les recombiner incorrectement. En revanche, le fine-tuning améliore l'**answer_relevancy** (0.76 vs 0.67) car le modèle produit des réponses plus directes et adaptées au style français 5G.

### 7.5 Synergie Fine-tuning + RAG

La combinaison est la plus performante sur tous les axes : le modèle fine-tuné comprend mieux les concepts 5G (réduction des malinterprétations du contexte), tandis que le RAG hybride lui fournit les informations à jour et précises du corpus. Cette approche est la recommandation pour tout déploiement en production.

### 7.6 Limites et perspectives

| Limite | Impact | Mitigation |
|--------|--------|------------|
| Dataset FT limité (15 exemples) | Underfitting possible | Augmenter à 100+ paires avec GPT-4 |
| Corpus en anglais, questions en français | Risque de mismatch | Déjà géré par multilingual-E5 |
| LLM juge RAGAS (GPT-4) | Coût API | Utiliser Mistral local comme juge |
| Pas d'évaluation humaine | Biais automatique | Annoter manuellement 30 exemples |

---

## 8. Conclusion

Ce travail démontre qu'une approche RAG bien conçue surpasse significativement un LLM brut sur un domaine technique spécialisé comme la 5G/3GPP. Les apports successifs de chaque technique sont mesurés et justifiés :

1. **Le retrieval seul (+48%)** est la composante la plus impactante.
2. **Le reranking (+12%)** améliore la précision du contexte.
3. **La recherche hybride (+5%)** renforce la robustesse sur les termes techniques.
4. **Le fine-tuning + RAG (+7.5%)** maximise les performances à l'échelle de production.

Pour un déploiement avec contraintes GPU, l'**Approche 4 (Hybrid Search)** offre le meilleur rapport performance/coût, atteignant 93% des performances de l'approche ultime sans nécessiter de GPU.

---

## Annexe A — Exemple de chunk récupéré

```json
{
  "chunk_id": "chunk_0042",
  "text_recursive": "The 5G-AKA procedure starts when the UE sends its SUCI...",
  "category": "security",
  "title": "5G Security Architecture and Protocols",
  "source": "expert",
  "score": 0.891,
  "rerank_score": 4.23
}
```

## Annexe B — Commandes de reproduction

```bash
# Activer l'environnement
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/macOS

# Phases 1-5 (sans GPU)
python run_all.py

# Évaluation RAGAS (avec clé OpenAI ou LLM local)
python run_all.py --phase 8

# Résultats dans :
# evaluation/results/comparison.csv
# evaluation/results/raw_results.json
```

## Annexe C — Références

- 3GPP TS 23.501 Release 16 — System Architecture for the 5G System
- 3GPP TS 33.501 — Security architecture and procedures for 5G System
- 3GPP TS 38.211 — NR Physical channels and modulation
- ITU-R M.2083 — IMT Vision — Framework and overall objectives
- ITU-R M.2410 — Minimum requirements for IMT-2020
- ETSI GS MEC 003 — Multi-access Edge Computing Framework
- O-RAN Alliance WG1 — Use Cases and Overall Architecture
- Lewis et al. (2020) — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
- Es et al. (2023) — RAGAS: Automated Evaluation of Retrieval Augmented Generation
