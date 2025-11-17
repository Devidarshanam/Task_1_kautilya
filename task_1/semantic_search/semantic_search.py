import argparse
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
import sys

def load_metadata(path):
    meta = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                meta.append(json.loads(line))
    return meta

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--index", default="semantic_search/index.faiss")
    parser.add_argument("--meta", default="semantic_search/metadata.jsonl")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    if not Path(args.index).exists():
        print("Index file not found!", file=sys.stderr)
        sys.exit(1)

    if not Path(args.meta).exists():
        print("Metadata file not found!", file=sys.stderr)
        sys.exit(1)

    index = faiss.read_index(args.index)
    metadata = load_metadata(args.meta)

    model = SentenceTransformer(args.model)
    q_emb = model.encode([args.query], convert_to_numpy=True)[0].astype("float32")

    faiss.normalize_L2(q_emb.reshape(1, -1))

    D, I = index.search(q_emb.reshape(1, -1), args.k)
    D = D[0].tolist()
    I = I[0].tolist()

    results = []
    for rank, (score, idx) in enumerate(zip(D, I), start=1):
        entry = metadata[idx]
        results.append({
            "rank": rank,
            "score": float(score),
            "chunk_id": entry.get("chunk_id"),
            "source": entry.get("source"),
            "type": entry.get("type"),
            "name": entry.get("name"),
            "text": entry.get("text")
        })

    output = {
        "query": args.query,
        "k": args.k,
        "results": results
    }

    print(json.dumps(output, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
