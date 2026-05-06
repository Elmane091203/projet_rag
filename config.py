import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Chemins ───────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
DATA_DIR       = BASE_DIR / "data" / "raw"
PROCESSED_DIR  = BASE_DIR / "data" / "processed"
CHUNKS_DIR     = PROCESSED_DIR / "chunks"
CLEANED_DIR    = PROCESSED_DIR / "cleaned"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
FAISS_DIR      = EMBEDDINGS_DIR / "faiss_index"
CHROMA_DIR     = EMBEDDINGS_DIR / "chroma_db"
MODELS_DIR     = BASE_DIR / "models"
FINETUNED_DIR  = MODELS_DIR / "finetuned"
EVAL_DIR       = BASE_DIR / "evaluation"
RESULTS_DIR    = EVAL_DIR / "results"

# ── LLMs Ollama ───────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODELS = {
    "mistral":  "mistral:7b-instruct",
    "llama3":   "llama3:8b-instruct",
    "phi3":     "phi3:mini",
    "gemma":    "gemma:7b-instruct",
}
DEFAULT_LLM = "mistral"

# ── Embeddings multilingues ───────────────────────────────────
EMBEDDING_MODELS = {
    "multilingual":  "intfloat/multilingual-e5-large",
    "minilm":        "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet_multi":   "paraphrase-multilingual-mpnet-base-v2",
    "bge_m3":        "BAAI/bge-m3",
}
DEFAULT_EMBEDDING = "multilingual"

# ── Chunking ──────────────────────────────────────────────────
CHUNK_SIZE    = 150   # mots — adapte aux documents courts du corpus
CHUNK_OVERLAP = 20
TOP_K         = 5

# ── Fine-tuning ───────────────────────────────────────────────
BASE_MODEL_FT   = "mistralai/Mistral-7B-Instruct-v0.2"
FINETUNED_MODEL = str(FINETUNED_DIR / "mistral-5g-fr")
DATASET_PATH    = str(BASE_DIR / "data" / "finetuning_dataset.json")

# ── Reranking ─────────────────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_INITIAL_K = 20
RERANKER_FINAL_K   = 3

# ── Prompt système ────────────────────────────────────────────
SYSTEM_PROMPT_FR = """Tu es un expert en télécommunications 5G.
Réponds TOUJOURS en français, de manière claire et structurée.
Base ta réponse UNIQUEMENT sur le contexte fourni ci-dessous.
Si le contexte ne contient pas l'information, dis-le explicitement.
Ne fabrique pas d'informations."""

# ── API Keys ──────────────────────────────────────────────────
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
