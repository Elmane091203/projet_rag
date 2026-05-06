"""
Approche 2 — RAG Simple (from scratch).
  1. Embedding avec sentence-transformers (multilingual-E5)
  2. Index FAISS pour la recherche par similarite cosinus
  3. Retrieval top-k
  4. Generation LLM avec contexte
"""
import json
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EMBEDDING_MODELS, DEFAULT_EMBEDDING, SYSTEM_PROMPT_FR,
    TOP_K, OLLAMA_MODELS, DEFAULT_LLM, CHUNKS_DIR, FAISS_DIR,
)

try:
    import faiss
    from sentence_transformers import SentenceTransformer
    import ollama
except ImportError as e:
    print(f"Dependance manquante : {e}")
    print("pip install faiss-cpu sentence-transformers ollama")
    raise


class SimpleRAGScratch:
    def __init__(self, chunks_path: str = None,
                 embedding_model: str = DEFAULT_EMBEDDING):
        chunks_path = chunks_path or str(CHUNKS_DIR / "chunks.json")

        model_name = EMBEDDING_MODELS[embedding_model]
        print(f"Chargement embedding : {model_name}")
        self.embedder = SentenceTransformer(model_name)
        self.embedding_key = embedding_model

        # Si l'index FAISS existe, le charger directement (evite recalcul ~2 min)
        faiss_path = FAISS_DIR / "faiss.index"
        chunks_meta_path = FAISS_DIR / "chunks_meta.json"
        if faiss_path.exists() and chunks_meta_path.exists():
            print(f"Index FAISS existant detecte — chargement direct.")
            self.index = faiss.read_index(str(faiss_path))
            with open(chunks_meta_path, encoding="utf-8") as f:
                self.chunks = json.load(f)
            self.texts = [c.get("text_recursive", "") for c in self.chunks]
            print(f"Index charge : {self.index.ntotal} vecteurs")
            return

        print(f"Chargement chunks : {chunks_path}")
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = json.load(f)

        # Pour E5, les passages doivent etre prefixes
        self.texts = [
            self._prefix_passage(c["text_recursive"]) for c in self.chunks
        ]

        print(f"Calcul des embeddings ({len(self.texts)} chunks)...")
        self.embeddings = self.embedder.encode(
            self.texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings.astype(np.float32))
        print(f"Index FAISS : {self.index.ntotal} vecteurs, dim={dim}")
        self.save_index()

    def _prefix_passage(self, text: str) -> str:
        """Prefixe requis pour le modele multilingual-E5."""
        if self.embedding_key == "multilingual":
            return f"passage: {text}"
        return text

    def _prefix_query(self, query: str) -> str:
        """Prefixe requis pour les requetes E5."""
        if self.embedding_key == "multilingual":
            return f"query: {query}"
        return query

    def save_index(self, path: str = None):
        path = Path(path or FAISS_DIR)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "faiss.index"))
        # Sauvegarder les chunks sans les textes bruts (economie disque)
        with open(path / "chunks_meta.json", "w", encoding="utf-8") as f:
            meta = [{k: v for k, v in c.items()
                     if k not in ("text_fixed",)} for c in self.chunks]
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"Index sauvegarde dans {path}")

    def load_index(self, path: str = None):
        path = Path(path or FAISS_DIR)
        self.index = faiss.read_index(str(path / "faiss.index"))
        with open(path / "chunks_meta.json", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.texts = [c.get("text_recursive", "") for c in self.chunks]
        print(f"Index charge : {self.index.ntotal} vecteurs")

    def retrieve(self, query: str, k: int = TOP_K) -> list:
        q_embed = self.embedder.encode(
            [self._prefix_query(query)],
            normalize_embeddings=True,
        ).astype(np.float32)

        scores, indices = self.index.search(q_embed, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            chunk = self.chunks[idx]
            results.append({
                "text":     chunk.get("text_recursive", ""),
                "score":    float(score),
                "metadata": {k: v for k, v in chunk.items()
                             if k not in ("text_fixed", "text_recursive")},
            })
        return results

    def generate(self, question: str, context_chunks: list,
                 model: str = DEFAULT_LLM) -> str:
        context = "\n\n---\n\n".join(
            f"[Source : {c['metadata'].get('title', '?')} "
            f"({c['metadata'].get('category', '?')})]\n{c['text']}"
            for c in context_chunks
        )
        prompt = (
            f"Contexte technique 5G :\n{context}\n\n"
            f"Question : {question}"
        )
        model_name = OLLAMA_MODELS.get(model, model)
        response = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_FR},
                {"role": "user",   "content": prompt},
            ],
            options={"temperature": 0.1},
        )
        return response["message"]["content"]

    def query(self, question: str, model: str = DEFAULT_LLM,
              k: int = TOP_K) -> dict:
        chunks  = self.retrieve(question, k=k)
        answer  = self.generate(question, chunks, model)
        return {
            "question": question,
            "answer":   answer,
            "chunks":   chunks,
            "approach": "simple_rag_scratch",
        }


if __name__ == "__main__":
    rag = SimpleRAGScratch()
    rag.save_index()

    questions = [
        "Comment fonctionne le reseau coeur 5G ?",
        "Qu'est-ce que le network slicing ?",
        "Comment fonctionne le 5G-AKA ?",
    ]
    for q in questions:
        result = rag.query(q)
        print(f"\nQuestion : {result['question']}")
        print(f"Reponse  : {result['answer'][:400]}...")
        print("Chunks utilises :")
        for c in result["chunks"]:
            print(f"  [{c['score']:.3f}] {c['metadata'].get('title', '?')}")
        print("-" * 60)
