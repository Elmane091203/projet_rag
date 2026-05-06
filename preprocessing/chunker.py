"""
Phase 1 — Preprocessing & Chunking du corpus 5G.
Produit data/processed/chunks/chunks.json
"""
import json
import re
import sys
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR, CHUNKS_DIR, CHUNK_SIZE, CHUNK_OVERLAP


# ── Nettoyage ─────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r'[═─]{3,}', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'^\s+|\s+$', '', text, flags=re.MULTILINE)
    return text.strip()


# ── Chunking fixed-size (par mots) ───────────────────────────

def chunk_fixed_size(text: str, chunk_size: int = CHUNK_SIZE,
                     overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i: i + chunk_size]))
        i += chunk_size - overlap
    return chunks


# ── Chunking récursif (structure du document) ─────────────────

def chunk_recursive(text: str, chunk_size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> List[str]:
    separators = ["\n\n", "\n", ". ", " "]

    def _split(t: str, seps: list) -> List[str]:
        if not seps or len(t.split()) <= chunk_size:
            return [t]
        sep = seps[0]
        parts = t.split(sep)
        result, current = [], ""
        for part in parts:
            candidate = (current + sep + part).strip() if current else part
            if len(candidate.split()) <= chunk_size:
                current = candidate
            else:
                if current:
                    result.append(current)
                current = part
        if current:
            result.append(current)
        # Si un bloc est encore trop grand, on récurse
        final = []
        for block in result:
            if len(block.split()) > chunk_size:
                final.extend(_split(block, seps[1:]))
            else:
                final.append(block)
        return final

    return _split(text, separators)


# ── Extraction des métadonnées depuis l'en-tête du fichier ────

def extract_metadata(filepath: Path, content: str) -> Dict:
    title, source, domain = "", "", ""
    for line in content.split('\n')[:8]:
        if line.startswith("TITLE:"):
            title = line.replace("TITLE:", "").strip()
        elif line.startswith("SOURCE:"):
            source = line.replace("SOURCE:", "").strip()
        elif line.startswith("DOMAIN:"):
            domain = line.replace("DOMAIN:", "").strip()
    return {
        "filename":  filepath.name,
        "category":  filepath.parent.name,
        "title":     title or filepath.stem.replace("_", " "),
        "source":    source or "5G Technical Corpus",
        "domain":    domain or filepath.parent.name,
        "language":  "en",
    }


# ── Pipeline principal ────────────────────────────────────────

def process_corpus(data_dir: Path = DATA_DIR,
                   output_dir: Path = CHUNKS_DIR,
                   chunk_size: int = CHUNK_SIZE,
                   overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_files = list(data_dir.rglob("*.txt"))
    print(f"Fichiers trouves : {len(txt_files)}")

    all_chunks = []
    chunk_id = 0

    for filepath in tqdm(txt_files, desc="Chunking"):
        content = filepath.read_text(encoding="utf-8", errors="replace")
        content = clean_text(content)
        meta = extract_metadata(filepath, content)

        fixed_chunks     = chunk_fixed_size(content, chunk_size, overlap)
        recursive_chunks = chunk_recursive(content, chunk_size, overlap)

        # Aligner les deux listes à la même longueur
        min_len = min(len(fixed_chunks), len(recursive_chunks))
        fixed_chunks     = fixed_chunks[:min_len]
        recursive_chunks = recursive_chunks[:min_len]

        for i, (fc, rc) in enumerate(zip(fixed_chunks, recursive_chunks)):
            all_chunks.append({
                "chunk_id":       f"chunk_{chunk_id:04d}",
                "text_fixed":     fc,
                "text_recursive": rc,
                **meta,
                "chunk_index":    i,
                "total_chunks":   min_len,
            })
            chunk_id += 1

    out_file = output_dir / "chunks.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"OK : {len(all_chunks)} chunks -> {out_file}")
    return all_chunks


if __name__ == "__main__":
    process_corpus()
