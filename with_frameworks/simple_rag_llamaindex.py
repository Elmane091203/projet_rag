"""
Approche 2 — RAG Simple avec LlamaIndex.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EMBEDDING_MODELS, DEFAULT_EMBEDDING, CHUNKS_DIR, OLLAMA_MODELS, DEFAULT_LLM

try:
    from llama_index.core import VectorStoreIndex, Document, Settings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.ollama import Ollama
except ImportError as e:
    print(f"Dependance manquante : {e}")
    print("pip install llama-index llama-index-embeddings-huggingface llama-index-llms-ollama")
    raise

SYSTEM_PROMPT = (
    "Tu es un expert 5G. Reponds TOUJOURS en francais "
    "en te basant uniquement sur le contexte fourni."
)


def build_llamaindex_rag(
    chunks_path: str = None,
    embedding_key: str = DEFAULT_EMBEDDING,
    llm_key: str = DEFAULT_LLM,
):
    chunks_path = chunks_path or str(CHUNKS_DIR / "chunks.json")

    Settings.embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODELS[embedding_key],
        embed_batch_size=32,
    )
    Settings.llm = Ollama(
        model=OLLAMA_MODELS.get(llm_key, llm_key),
        request_timeout=120.0,
        system_prompt=SYSTEM_PROMPT,
        temperature=0.1,
    )

    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)

    documents = [
        Document(
            text=c["text_recursive"],
            metadata={"title": c["title"], "category": c["category"]},
        )
        for c in chunks
    ]

    index = VectorStoreIndex.from_documents(documents, show_progress=True)
    query_engine = index.as_query_engine(
        similarity_top_k=5,
        response_mode="tree_summarize",
    )
    return query_engine


if __name__ == "__main__":
    engine = build_llamaindex_rag()
    questions = [
        "Explique le role de l'AMF dans l'architecture 5G.",
        "Qu'est-ce que le Massive MIMO ?",
    ]
    for q in questions:
        response = engine.query(q)
        print(f"\nQuestion : {q}")
        print(f"Reponse  : {str(response)[:400]}...")
        for node in response.source_nodes:
            print(f"  Score: {node.score:.3f} | {node.metadata.get('title', '?')}")
        print("-" * 60)
