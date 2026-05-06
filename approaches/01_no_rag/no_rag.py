"""
Approche 1 — Sans RAG (Baseline).
Le LLM repond directement sans aucun contexte externe.
But : mesurer les hallucinations sur des questions 5G pointues.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import SYSTEM_PROMPT_FR, OLLAMA_MODELS, DEFAULT_LLM

try:
    import ollama
except ImportError:
    print("Installez ollama : pip install ollama")
    raise


def query_no_rag(question: str, model: str = DEFAULT_LLM) -> str:
    """Envoie la question directement au LLM sans contexte."""
    model_name = OLLAMA_MODELS.get(model, model)
    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_FR},
            {"role": "user",   "content": question},
        ],
        options={"temperature": 0.1},
    )
    return response["message"]["content"]


if __name__ == "__main__":
    questions = [
        "Qu'est-ce que le S-NSSAI dans la 5G ?",
        "Comment fonctionne le protocole 5G-AKA ?",
        "Quelle est la difference entre NSA et SA en 5G ?",
        "Quel est le role de l'AMF dans le coeur 5G ?",
        "Qu'est-ce que le Massive MIMO ?",
    ]
    for q in questions:
        print(f"\nQuestion : {q}")
        answer = query_no_rag(q)
        print(f"Reponse  : {answer[:300]}...")
        print("-" * 60)
