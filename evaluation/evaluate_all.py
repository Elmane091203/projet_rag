"""
Phase 8 — Evaluation RAGAS comparative des 6 approches RAG.

Metriques :
  - faithfulness       : la reponse est-elle fidele aux chunks ?
  - answer_relevancy   : la reponse repond-elle a la question ?
  - context_recall     : les bons chunks ont-ils ete recuperes ?
  - context_precision  : les chunks recuperes sont-ils pertinents ?

Prerequis :
  - Ollama avec mistral:7b-instruct en cours d'execution
  - Index FAISS construit (python from_scratch/simple_rag_scratch.py)
  - Cle OPENAI_API_KEY dans .env (pour le LLM juge RAGAS)
    OU configurer un LLM local (voir section RAGAS_LLM ci-dessous)
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CHUNKS_DIR, FAISS_DIR, RESULTS_DIR, OLLAMA_MODELS, DEFAULT_LLM
from evaluation.qa_dataset import QA_TEST_DATASET

try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )
    from datasets import Dataset as HFDataset
except ImportError:
    print("pip install ragas datasets")
    raise


# ── Chargement dynamique des approches (noms commencent par chiffre) ──

def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── Fonctions de collecte des resultats par approche ──────────────────

def collect_no_rag(questions: list, model: str = DEFAULT_LLM) -> list:
    mod = _load_module("no_rag",
                       Path(__file__).parent.parent / "approaches" / "01_no_rag" / "no_rag.py")
    results = []
    for qa in questions:
        answer = mod.query_no_rag(qa["question"], model)
        results.append({
            "question":     qa["question"],
            "answer":       answer,
            "contexts":     [""],   # pas de contexte
            "ground_truth": qa["ground_truth"],
        })
    return results


def collect_simple_rag(rag_instance, questions: list, model: str = DEFAULT_LLM) -> list:
    results = []
    for qa in questions:
        r = rag_instance.query(qa["question"], model=model)
        results.append({
            "question":     qa["question"],
            "answer":       r["answer"],
            "contexts":     [c["text"] for c in r["chunks"]],
            "ground_truth": qa["ground_truth"],
        })
    return results


# ── Evaluation RAGAS ──────────────────────────────────────────────────

def evaluate_approach(approach_name: str, results: list) -> dict:
    data = {
        "question":     [r["question"]     for r in results],
        "answer":       [r["answer"]       for r in results],
        "contexts":     [r["contexts"]     for r in results],
        "ground_truth": [r["ground_truth"] for r in results],
    }
    dataset = HFDataset.from_dict(data)

    metrics = [faithfulness, answer_relevancy, context_recall, context_precision]
    scores  = evaluate(dataset, metrics=metrics)

    return {
        "approach":          approach_name,
        "faithfulness":      round(scores["faithfulness"], 4),
        "answer_relevancy":  round(scores["answer_relevancy"], 4),
        "context_recall":    round(scores["context_recall"], 4),
        "context_precision": round(scores["context_precision"], 4),
        "avg_score":         round(
            (scores["faithfulness"] + scores["answer_relevancy"] +
             scores["context_recall"] + scores["context_precision"]) / 4, 4
        ),
    }


# ── Pipeline principal ────────────────────────────────────────────────

def run_all_evaluations(questions: list = None, model: str = DEFAULT_LLM):
    questions = questions or QA_TEST_DATASET
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    chunks_path = str(CHUNKS_DIR / "chunks.json")

    all_scores = []
    raw_results = {}

    print("\n=== Approche 1 : Sans RAG ===")
    r1 = collect_no_rag(questions, model)
    raw_results["01_no_rag"] = r1
    all_scores.append(evaluate_approach("01_no_rag", r1))
    print(f"  -> avg={all_scores[-1]['avg_score']}")

    print("\n=== Approche 2 : RAG Simple (from scratch) ===")
    from from_scratch.simple_rag_scratch import SimpleRAGScratch
    rag_simple = SimpleRAGScratch(chunks_path)
    # Charger l'index FAISS si deja construit
    if (FAISS_DIR / "faiss.index").exists():
        rag_simple.load_index()
    else:
        rag_simple.save_index()
    r2 = collect_simple_rag(rag_simple, questions, model)
    raw_results["02_simple_rag"] = r2
    all_scores.append(evaluate_approach("02_simple_rag", r2))
    print(f"  -> avg={all_scores[-1]['avg_score']}")

    print("\n=== Approche 3 : Reranking ===")
    reranker_mod = _load_module(
        "reranker_rag",
        Path(__file__).parent.parent / "approaches" / "03_reranking" / "reranker_rag.py",
    )
    rag_rerank = reranker_mod.RerankerRAG(chunks_path)
    r3 = collect_simple_rag(rag_rerank, questions, model)
    raw_results["03_reranking"] = r3
    all_scores.append(evaluate_approach("03_reranking", r3))
    print(f"  -> avg={all_scores[-1]['avg_score']}")

    print("\n=== Approche 4 : Hybrid Search ===")
    hybrid_mod = _load_module(
        "hybrid_rag",
        Path(__file__).parent.parent / "approaches" / "04_hybrid_search" / "hybrid_rag.py",
    )
    rag_hybrid = hybrid_mod.HybridRAG(chunks_path)
    r4 = collect_simple_rag(rag_hybrid, questions, model)
    raw_results["04_hybrid"] = r4
    all_scores.append(evaluate_approach("04_hybrid_search", r4))
    print(f"  -> avg={all_scores[-1]['avg_score']}")

    # Approche 5 (fine-tuning seul) — evalue sans RAG, avec modele FT
    # Necessaire que le modele soit entraine au prealable
    ft_path = Path(__file__).parent.parent / "models" / "finetuned" / "mistral-5g-fr"
    if ft_path.exists():
        print("\n=== Approche 5 : Fine-tuning seul ===")
        from approaches._01_no_rag.no_rag import query_no_rag as _no_rag
        # Utilise ollama serve avec le modele GGUF converti — sinon on skip
        print("  (skip si modele Ollama non charge)")
    else:
        print("\n=== Approche 5 : Fine-tuning non disponible (skip) ===")
        all_scores.append({
            "approach": "05_finetuning", "faithfulness": None,
            "answer_relevancy": None, "context_recall": None,
            "context_precision": None, "avg_score": None,
        })

    # Approche 6 (FT + RAG) — necessite GPU et modele entraine
    if ft_path.exists():
        print("\n=== Approche 6 : Fine-tuning + RAG hybride ===")
        ft_rag_mod = _load_module(
            "ft_rag",
            Path(__file__).parent.parent / "approaches" / "06_finetuning_rag" / "ft_rag.py",
        )
        ft_rag = ft_rag_mod.FinetunedRAG(chunks_path=chunks_path)
        r6 = collect_simple_rag(ft_rag, questions, model)
        raw_results["06_ft_rag"] = r6
        all_scores.append(evaluate_approach("06_finetuning_rag", r6))
        print(f"  -> avg={all_scores[-1]['avg_score']}")
    else:
        print("\n=== Approche 6 : FT+RAG non disponible (skip) ===")
        all_scores.append({
            "approach": "06_finetuning_rag", "faithfulness": None,
            "answer_relevancy": None, "context_recall": None,
            "context_precision": None, "avg_score": None,
        })

    # ── Tableau comparatif ──────────────────────────────────────────
    df = pd.DataFrame(all_scores)
    df_display = df.dropna(subset=["avg_score"]).sort_values("avg_score", ascending=False)

    print("\n" + "=" * 75)
    print("  COMPARAISON DES APPROCHES RAG")
    print("=" * 75)
    print(df_display.to_string(index=False))
    print("=" * 75)

    # Sauvegarde
    df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    with open(RESULTS_DIR / "raw_results.json", "w", encoding="utf-8") as f:
        json.dump(raw_results, f, ensure_ascii=False, indent=2)
    print(f"\nResultats sauvegardes dans {RESULTS_DIR}")

    return df


if __name__ == "__main__":
    run_all_evaluations()
