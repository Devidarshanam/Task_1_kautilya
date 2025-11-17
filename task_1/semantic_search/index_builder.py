import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import re

# -------------------------
# Utilities
# -------------------------
def read_all_files(dpath):
    p = Path(dpath)
    files = []
    for ext in ("*.json", "*.md", "*.markdown", "*.txt"):
        files += list(p.rglob(ext))
    return files

def extract_text_from_postman_collection(obj):
    """
    Extract endpoint descriptions from Postman-style collections.
    """
    chunks = []

    def walk(items, parent_name=None):
        for it in items or []:
            name = it.get("name") or parent_name or ""
            if "request" in it:
                req = it.get("request", {})
                desc = ""
                if isinstance(req.get("description"), str):
                    desc = req["description"]
                item_desc = it.get("description") or ""
                text = "\n\n".join([s for s in [name, item_desc, desc] if s])
                chunks.append((text, {"type": "postman_item", "name": name}))

            if "item" in it:
                walk(it["item"], name)

    if "item" in obj:
        walk(obj["item"])
    elif "items" in obj:
        walk(obj["items"])
    return chunks

def split_text_to_chunks(text, max_words=180, overlap_words=40):
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]

    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+max_words]
        chunks.append(" ".join(chunk_words).strip())
        i += max_words - overlap_words
    return chunks

def extract_chunks_from_file(path: Path):
    path = Path(path)
    chunks = []

    try:
        if path.suffix.lower() in [".md", ".markdown", ".txt"]:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            parts = re.split(r'\n\s*\n', txt)
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                for c in split_text_to_chunks(p):
                    chunks.append((c, {"source": str(path), "type": "md"}))

        elif path.suffix.lower() == ".json":
            obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            postman_chunks = extract_text_from_postman_collection(obj)

            if postman_chunks:
                for text, meta in postman_chunks:
                    if not text.strip():
                        continue
                    for c in split_text_to_chunks(text):
                        meta2 = {"source": str(path), **meta}
                        chunks.append((c, meta2))
            else:
                # fallback: treat whole json as text
                text = json.dumps(obj, ensure_ascii=False)
                for c in split_text_to_chunks(text):
                    chunks.append((c, {"source": str(path), "type": "json_raw"}))

    except Exception as e:
        print(f"Warning: cannot parse {path}: {e}")

    return chunks

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs_dir", required=True)
    parser.add_argument("--out_index", default="semantic_search/index.faiss")
    parser.add_argument("--out_meta", default="semantic_search/metadata.jsonl")
    parser.add_argument("--out_emb", default="semantic_search/embeddings.npy")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_index), exist_ok=True)

    if os.path.exists(args.out_index) and not args.rebuild:
        print("Index already exists. Use --rebuild to overwrite.")
        return

    files = read_all_files(args.docs_dir)
    print("Found files:", len(files))

    all_texts = []
    all_meta = []

    for f in files:
        chunks = extract_chunks_from_file(f)
        for text, meta in chunks:
            text = text.strip()
            if len(text) < 15:
                continue
            idx = len(all_texts)
            meta_rec = {
                "chunk_id": f"chunk_{idx}",
                "source": meta.get("source"),
                "type": meta.get("type"),
                "name": meta.get("name")
            }
            all_texts.append(text)
            all_meta.append(meta_rec)

    print("Total chunks:", len(all_texts))
    if not all_texts:
        print("No chunks found!")
        return

    # Embeddings
    print("Loading model:", args.model)
    model = SentenceTransformer(args.model)

    embeddings = []
    for i in tqdm(range(0, len(all_texts), args.batch_size), desc="Embedding"):
        batch = all_texts[i:i+args.batch_size]
        emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        embeddings.append(emb.astype("float32"))

    embeddings = np.vstack(embeddings)
    print("Embedding shape:", embeddings.shape)

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Save
    faiss.write_index(index, args.out_index)
    np.save(args.out_emb, embeddings)

    with open(args.out_meta, "w", encoding="utf-8") as f:
        for m, text in zip(all_meta, all_texts):
            rec = {**m, "text": text}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Index saved:", args.out_index)
    print("Metadata saved:", args.out_meta)
    print("Embeddings saved:", args.out_emb)
    print("Done.")

if __name__ == "__main__":
    main()
