"""
Approche 6 — Fine-tuning + RAG Hybride.
Utilise le modele fine-tune 5G + la recherche hybride (BM25 + FAISS + RRF).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import BASE_MODEL_FT, FINETUNED_MODEL, CHUNKS_DIR
import importlib.util as _ilu

def _load_hybrid_rag():
    spec = _ilu.spec_from_file_location(
        "hybrid_rag",
        Path(__file__).parent.parent / "04_hybrid_search" / "hybrid_rag.py",
    )
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.HybridRAG

HybridRAG = _load_hybrid_rag()

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
except ImportError as e:
    print(f"Dependance manquante : {e}")
    raise


class FinetunedRAG:
    def __init__(
        self,
        base_model: str = BASE_MODEL_FT,
        finetuned_path: str = FINETUNED_MODEL,
        chunks_path: str = None,
    ):
        chunks_path = chunks_path or str(CHUNKS_DIR / "chunks.json")

        if not Path(finetuned_path).exists():
            raise FileNotFoundError(
                f"Modele fine-tune introuvable : {finetuned_path}\n"
                "Executez d'abord : python approaches/05_finetuning/finetune_qlora.py"
            )

        print(f"Chargement du modele fine-tune depuis {finetuned_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(finetuned_path)
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            load_in_4bit=True,
            device_map="auto",
        )
        self.model = PeftModel.from_pretrained(base, finetuned_path)
        self.model.eval()

        print("Initialisation du RAG hybride...")
        self.rag = HybridRAG(chunks_path)

    def _generate(self, question: str, context: str) -> str:
        prompt = (
            "### Instruction:\n"
            "Tu es un expert 5G. Reponds en francais en te basant sur ce contexte :\n"
            f"{context}\n\n"
            f"Question : {question}\n\n"
            "### Response:\n"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text.split("### Response:")[-1].strip()

    def query(self, question: str, top_context: int = 3) -> dict:
        dense_res  = self.rag.dense_search(question, k=20)
        sparse_res = self.rag.bm25_search(question, k=20)
        fused      = self.rag.rrf_fusion(dense_res, sparse_res, top_n=top_context)

        context = "\n\n".join(
            c.get("text", c.get("text_recursive", "")) for c in fused
        )
        answer = self._generate(question, context)

        return {
            "question": question,
            "answer":   answer,
            "chunks":   fused,
            "approach": "finetuning_rag",
        }


if __name__ == "__main__":
    try:
        ft_rag = FinetunedRAG()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    questions = [
        "Comment fonctionne le 5G-AKA ?",
        "Qu'est-ce que le S-NSSAI ?",
    ]
    for q in questions:
        result = ft_rag.query(q)
        print(f"\nQuestion : {result['question']}")
        print(f"Reponse  : {result['answer'][:400]}...")
        print("-" * 60)
