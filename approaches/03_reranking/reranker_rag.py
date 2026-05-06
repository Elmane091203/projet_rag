"""
Approche 3 — RAG + Reranking (Cross-Encoder).
Pipeline :
  1. Retrieval etendu (top-20 candidats via FAISS)
  2. Cross-Encoder pour renoter chaque paire (question, passage)
  3. Selection top-3 meilleurs passages
  4. Generation LLM en francais
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    RERANKER_MODEL, RERANKER_INITIAL_K, RERANKER_FINAL_K,
    DEFAULT_LLM, CHUNKS_DIR, FAISS_DIR,
)
from from_scratch.simple_rag_scratch import SimpleRAGScratch

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    print("pip install sentence-transformers")
    raise


class RerankerRAG(SimpleRAGScratch):
    def __init__(self, chunks_path: str = None, embedding_model: str = "multilingual"):
        super().__init__(chunks_path, embedding_model)
        print(f"Chargement reranker : {RERANKER_MODEL}")
        self.reranker = CrossEncoder(RERANKER_MODEL)

    def rerank(self, query: str, candidates: list, top_n: int = RERANKER_FINAL_K) -> list:
        """Renoter les candidats via cross-encoder (query, passage) ensemble."""
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)

        for i, c in enumerate(candidates):
            c["rerank_score"] = float(scores[i])

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_n]

    def query(self, question: str, model: str = DEFAULT_LLM,
              initial_k: int = RERANKER_INITIAL_K,
              final_k: int = RERANKER_FINAL_K) -> dict:
        candidates = self.retrieve(question, k=initial_k)
        reranked   = self.rerank(question, candidates, top_n=final_k)
        answer     = self.generate(question, reranked, model)
        return {
            "question":  question,
            "answer":    answer,
            "chunks":    reranked,
            "approach":  "reranking",
            "initial_k": initial_k,
            "final_k":   final_k,
        }


if __name__ == "__main__":
    rag = RerankerRAG()

    questions = [
        "Comment fonctionne le 5G-AKA etape par etape ?",
        "Quels sont les avantages du Massive MIMO ?",
        "Qu'est-ce que le S-NSSAI ?",
    ]
    for q in questions:
        result = rag.query(q)
        print(f"\nQuestion : {result['question']}")
        print(f"Reponse  : {result['answer'][:400]}...")
        print(f"Chunks apres reranking :")
        for c in result["chunks"]:
            print(f"  [FAISS={c['score']:.3f} | Rerank={c.get('rerank_score', 0):.3f}] "
                  f"{c['metadata'].get('title', '?')}")
        print("-" * 60)
