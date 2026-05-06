"""
Interface web pour tester les approches RAG 5G.
Usage : python app.py
"""
import sys
import threading
import importlib.util
from pathlib import Path
from flask import Flask, render_template, request, jsonify

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from config import CHUNKS_DIR, FAISS_DIR, OLLAMA_MODELS, DEFAULT_LLM

app = Flask(__name__)

# ── État global ─────────────────────────────────────────────────
_instances = {}          # approche → instance chargée
_status    = {}          # approche → "idle" | "loading" | "ready" | "error:<msg>"


def _load_in_thread(name: str):
    """Charge une approche dans un thread séparé pour ne pas bloquer Flask."""
    _status[name] = "loading"
    try:
        if name == "no_rag":
            spec = importlib.util.spec_from_file_location(
                "no_rag", ROOT / "approaches" / "01_no_rag" / "no_rag.py"
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _instances[name] = mod

        elif name == "simple_rag":
            from from_scratch.simple_rag_scratch import SimpleRAGScratch
            _instances[name] = SimpleRAGScratch(str(CHUNKS_DIR / "chunks.json"))

        elif name == "reranking":
            spec = importlib.util.spec_from_file_location(
                "reranker_rag",
                ROOT / "approaches" / "03_reranking" / "reranker_rag.py",
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _instances[name] = mod.RerankerRAG(str(CHUNKS_DIR / "chunks.json"))

        elif name == "hybrid":
            spec = importlib.util.spec_from_file_location(
                "hybrid_rag",
                ROOT / "approaches" / "04_hybrid_search" / "hybrid_rag.py",
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _instances[name] = mod.HybridRAG(str(CHUNKS_DIR / "chunks.json"))

        _status[name] = "ready"
        print(f"[OK] Approche '{name}' prête.")
    except Exception as e:
        _status[name] = f"error:{e}"
        print(f"[ERR] Approche '{name}' : {e}")


# ── Routes ──────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/load/<approach>", methods=["POST"])
def load_approach(approach):
    """Déclenche le chargement d'une approche en arrière-plan."""
    valid = {"no_rag", "simple_rag", "reranking", "hybrid"}
    if approach not in valid:
        return jsonify({"error": "Approche inconnue"}), 400

    current = _status.get(approach, "idle")
    if current in ("loading", "ready"):
        return jsonify({"status": current})

    t = threading.Thread(target=_load_in_thread, args=(approach,), daemon=True)
    t.start()
    return jsonify({"status": "loading"})


@app.route("/status")
def status():
    faiss_ok = (FAISS_DIR / "faiss.index").exists()
    return jsonify({
        "faiss_index": faiss_ok,
        "approaches":  {k: _status.get(k, "idle") for k in
                        ["no_rag", "simple_rag", "reranking", "hybrid"]},
    })


@app.route("/query", methods=["POST"])
def query():
    data     = request.json
    question = data.get("question", "").strip()
    approach = data.get("approach", "simple_rag")
    model    = data.get("model", DEFAULT_LLM)

    if not question:
        return jsonify({"error": "Question vide"}), 400

    st = _status.get(approach, "idle")
    if st == "loading":
        return jsonify({"error": "Modèle en cours de chargement, patientez..."}), 503
    if st != "ready":
        return jsonify({"error": f"Approche non chargée (état : {st})"}), 503

    try:
        inst = _instances[approach]

        if approach == "no_rag":
            answer = inst.query_no_rag(question, model=model)
            return jsonify({"answer": answer, "chunks": [], "approach": approach})

        result = inst.query(question, model=model)
        chunks_out = []
        for c in result.get("chunks", []):
            chunks_out.append({
                "title":    c.get("metadata", {}).get("title", "—"),
                "category": c.get("metadata", {}).get("category", "—"),
                "score":    round(c.get("score", 0), 3),
                "rerank":   round(c.get("rerank_score", 0), 3) if "rerank_score" in c else None,
                "rrf":      round(c.get("rrf_score", 0), 4) if "rrf_score" in c else None,
                "text":     c.get("text", "")[:300],
            })

        return jsonify({"answer": result["answer"], "chunks": chunks_out, "approach": approach})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Démarrage — pré-chargement de 'simple_rag' en arrière-plan...")
    threading.Thread(target=_load_in_thread, args=("simple_rag",), daemon=True).start()
    app.run(debug=False, port=5000, threaded=True)
