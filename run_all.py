"""
Script principal — Lance toutes les phases du projet RAG dans l'ordre.

Usage :
  python run_all.py              # Phases 1, 2, 3, 4, 5 (pas GPU)
  python run_all.py --phase 1    # Phase specifique uniquement
  python run_all.py --phase 8    # Evaluation RAGAS finale
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from config import CHUNKS_DIR, FAISS_DIR


def phase1_preprocessing():
    print("\n" + "=" * 60)
    print("PHASE 1 — Preprocessing & Chunking")
    print("=" * 60)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "chunker", ROOT / "preprocessing" / "chunker.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.process_corpus()


def phase2_no_rag():
    print("\n" + "=" * 60)
    print("PHASE 2 — Approche 1 : Sans RAG (Baseline)")
    print("=" * 60)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "no_rag", ROOT / "approaches" / "01_no_rag" / "no_rag.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    questions = [
        "Qu'est-ce que le S-NSSAI dans la 5G ?",
        "Comment fonctionne le protocole 5G-AKA ?",
        "Quelle est la difference entre NSA et SA en 5G ?",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        ans = mod.query_no_rag(q)
        print(f"R: {ans[:300]}...")


def phase3_simple_rag():
    print("\n" + "=" * 60)
    print("PHASE 3 — Approche 2 : RAG Simple (FAISS)")
    print("=" * 60)
    from from_scratch.simple_rag_scratch import SimpleRAGScratch

    chunks_path = str(CHUNKS_DIR / "chunks.json")
    rag = SimpleRAGScratch(chunks_path)

    if (FAISS_DIR / "faiss.index").exists():
        print("Index FAISS existant charge.")
        rag.load_index()
    else:
        rag.save_index()

    questions = [
        "Comment fonctionne le reseau coeur 5G ?",
        "Qu'est-ce que le network slicing ?",
    ]
    for q in questions:
        r = rag.query(q)
        print(f"\nQ: {r['question']}")
        print(f"R: {r['answer'][:300]}...")
        for c in r["chunks"]:
            print(f"  [{c['score']:.3f}] {c['metadata'].get('title', '?')}")


def phase4_reranking():
    print("\n" + "=" * 60)
    print("PHASE 4 — Approche 3 : Reranking (Cross-Encoder)")
    print("=" * 60)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "reranker_rag",
        ROOT / "approaches" / "03_reranking" / "reranker_rag.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rag = mod.RerankerRAG(str(CHUNKS_DIR / "chunks.json"))
    q   = "Comment fonctionne le 5G-AKA etape par etape ?"
    r   = rag.query(q)
    print(f"\nQ: {r['question']}")
    print(f"R: {r['answer'][:300]}...")


def phase5_hybrid():
    print("\n" + "=" * 60)
    print("PHASE 5 — Approche 4 : Hybrid Search (BM25 + FAISS + RRF)")
    print("=" * 60)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "hybrid_rag",
        ROOT / "approaches" / "04_hybrid_search" / "hybrid_rag.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rag = mod.HybridRAG(str(CHUNKS_DIR / "chunks.json"))
    q   = "Quels sont les KPIs 5G selon l'ITU-R ?"
    r   = rag.query(q)
    print(f"\nQ: {r['question']}")
    print(f"R: {r['answer'][:300]}...")


def phase6_generate_dataset():
    print("\n" + "=" * 60)
    print("PHASE 6 — Generation du dataset de fine-tuning")
    print("=" * 60)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "generate_dataset",
        ROOT / "approaches" / "05_finetuning" / "generate_dataset.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.generate_dataset()


def phase8_evaluation():
    print("\n" + "=" * 60)
    print("PHASE 8 — Evaluation RAGAS comparative")
    print("=" * 60)
    from evaluation.evaluate_all import run_all_evaluations
    run_all_evaluations()


PHASES = {
    1: phase1_preprocessing,
    2: phase2_no_rag,
    3: phase3_simple_rag,
    4: phase4_reranking,
    5: phase5_hybrid,
    6: phase6_generate_dataset,
    8: phase8_evaluation,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Projet RAG 5G — Lancement des phases")
    parser.add_argument("--phase", type=int, choices=list(PHASES.keys()),
                        help="Numero de phase a executer (defaut: toutes)")
    args = parser.parse_args()

    if args.phase:
        t0 = time.time()
        PHASES[args.phase]()
        print(f"\nPhase {args.phase} terminee en {time.time()-t0:.1f}s")
    else:
        for num in [1, 2, 3, 4, 5, 6]:
            t0 = time.time()
            try:
                PHASES[num]()
                print(f"\n[OK] Phase {num} — {time.time()-t0:.1f}s")
            except Exception as e:
                print(f"\n[ERREUR] Phase {num} : {e}")
