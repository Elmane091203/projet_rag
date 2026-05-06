"""
Approche 2 — RAG Simple avec LangChain + ChromaDB.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EMBEDDING_MODELS, DEFAULT_EMBEDDING, CHUNKS_DIR,
    CHROMA_DIR, OLLAMA_MODELS, DEFAULT_LLM,
)

try:
    from langchain_community.vectorstores import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.llms import Ollama
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate
    from langchain.schema import Document
except ImportError as e:
    print(f"Dependance manquante : {e}")
    print("pip install langchain langchain-community chromadb")
    raise

TEMPLATE_FR = """Tu es un expert 5G. Reponds TOUJOURS en francais.
Utilise uniquement le contexte suivant pour repondre.
Si l'information n'est pas dans le contexte, dis-le explicitement.

Contexte :
{context}

Question : {question}
Reponse en francais :"""


def build_langchain_rag(
    chunks_path: str = None,
    persist_dir: str = None,
    embedding_key: str = DEFAULT_EMBEDDING,
    llm_key: str = DEFAULT_LLM,
) -> "RetrievalQA":
    chunks_path = chunks_path or str(CHUNKS_DIR / "chunks.json")
    persist_dir  = persist_dir  or str(CHROMA_DIR)

    with open(chunks_path, encoding="utf-8") as f:
        chunks_data = json.load(f)

    docs = [
        Document(
            page_content=c["text_recursive"],
            metadata={"title": c["title"], "category": c["category"]},
        )
        for c in chunks_data
    ]

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODELS[embedding_key],
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_dir,
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )

    llm = Ollama(
        model=OLLAMA_MODELS.get(llm_key, llm_key),
        temperature=0.1,
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=TEMPLATE_FR,
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain


if __name__ == "__main__":
    chain = build_langchain_rag()
    questions = [
        "Qu'est-ce que le network slicing en 5G ?",
        "Comment fonctionne le coeur 5G (5GC) ?",
    ]
    for q in questions:
        result = chain({"query": q})
        print(f"\nQuestion : {q}")
        print(f"Reponse  : {result['result'][:400]}...")
        print(f"Sources  : {[d.metadata.get('title') for d in result['source_documents'][:3]]}")
        print("-" * 60)
