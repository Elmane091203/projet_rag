"""
Approche 4 — Hybrid Search = Dense (FAISS) + Sparse (BM25) + RRF.
Reciprocal Rank Fusion (RRF) combine les deux classements.
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import TOP_K, DEFAULT_LLM, CHUNKS_DIR
from from_scratch.simple_rag_scratch import SimpleRAGScratch

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    print("pip install rank-bm25")
    raise


class HybridRAG(SimpleRAGScratch):
    def __init__(self, chunks_path: str = None, embedding_model: str = "multilingual"):
        super().__init__(chunks_path, embedding_model)

        print("Construction de l'index BM25...")
        tokenized = [text.lower().split() for text in
                     [c.get("text_recursive", "") for c in self.chunks]]
        self.bm25 = BM25Okapi(tokenized)
        print("BM25 pret.")

    def bm25_search(self, query: str, k: int = 20) -> list:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        return [
            {
                "idx":        int(i),
                "text":       self.chunks[i].get("text_recursive", ""),
                "bm25_score": float(scores[i]),
                "chunk_id":   self.chunks[i].get("chunk_id", f"chunk_{i}"),
                "metadata":   {k: v for k, v in self.chunks[i].items()
                               if k not in ("text_fixed", "text_recursive")},
            }
            for i in top_indices
        ]

    def dense_search(self, query: str, k: int = 20) -> list:
        results = self.retrieve(query, k=k)
        for i, r in enumerate(results):
            r["dense_rank"] = i + 1
            r["chunk_id"]   = r["metadata"].get("chunk_id", f"dense_{i}")
        return results

    def rrf_fusion(self, dense_results: list, sparse_results: list,
                   rrf_k: int = 60, top_n: int = TOP_K) -> list:
        """
        RRF : score(d) = sum(1 / (rrf_k + rank(d)))
        rrf_k=60 est l'hyperparametre standard de la litterature.
        """
        rrf_scores = {}
        doc_store  = {}

        for rank, r in enumerate(dense_results, 1):
            cid = r.get("chunk_id", f"d_{rank}")
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            doc_store[cid]  = r

        sparse_sorted = sorted(sparse_results, key=lambda x: x["bm25_score"], reverse=True)
        for rank, r in enumerate(sparse_sorted, 1):
            cid = r.get("chunk_id", f"s_{rank}")
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in doc_store:
                doc_store[cid] = r

        fused = sorted(
            [{"chunk_id": cid, "rrf_score": score, **doc_store[cid]}
             for cid, score in rrf_scores.items() if cid in doc_store],
            key=lambda x: x["rrf_score"],
            reverse=True,
        )
        return fused[:top_n]

    def query(self, question: str, model: str = DEFAULT_LLM,
              k_dense: int = 20, k_sparse: int = 20) -> dict:
        dense_res  = self.dense_search(question, k=k_dense)
        sparse_res = self.bm25_search(question, k=k_sparse)
        fused      = self.rrf_fusion(dense_res, sparse_res)
        answer     = self.generate(question, fused, model)
        return {
            "question": question,
            "answer":   answer,
            "chunks":   fused,
            "approach": "hybrid_search",
        }


if __name__ == "__main__":
    rag = HybridRAG()
    questions = [
        "Quels sont les types de handover en 5G ?",
        "Comment fonctionne le MEC avec la 5G ?",
        "Quels sont les KPIs 5G selon l'ITU-R ?",
    ]
    for q in questions:
        result = rag.query(q)
        print(f"\nQuestion : {result['question']}")
        print(f"Reponse  : {result['answer'][:400]}...")
        print(f"Chunks fusionnes (RRF) :")
        for c in result["chunks"]:
            print(f"  [RRF={c.get('rrf_score', 0):.4f}] "
                  f"{c.get('metadata', {}).get('title', c.get('chunk_id', '?'))}")
        print("-" * 60)
