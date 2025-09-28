"""
build_index.py

Usage:
    python build_index.py --input data/my_corpus.txt --out_dir index_dir --model all-MiniLM-L6-v2 --chunk_size 800 --chunk_overlap 100

This script:
 - reads the text file
 - splits into chunks (with overlap)
 - embeds chunks with sentence-transformers
 - builds a Faiss index
 - saves index and metadata to out_dir
"""

import os
import argparse
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import json
from tqdm import tqdm
import math

def chunk_text(text, chunk_size=800, overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap
    return chunks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input text file")
    parser.add_argument("--out_dir", required=True, help="Output directory to store index and metadata")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model")
    parser.add_argument("--chunk_size", type=int, default=800)
    parser.add_argument("--chunk_overlap", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text, args.chunk_size, args.chunk_overlap)
    print(f"Created {len(chunks)} chunks.")

    model = SentenceTransformer(args.model)
    embeddings = []
    batch_size = 64
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        batch = chunks[i:i+batch_size]
        emb = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        embeddings.append(emb)
    embeddings = np.vstack(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine-sim via inner product on normalized vectors
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(args.out_dir, "faiss.index"))
    # save chunks and metadata
    metadata = {
        "chunks": chunks,
        "model": args.model,
        "dim": dim
    }
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # save embedding normalization flag (we normalized before adding)
    print("Index and metadata saved to", args.out_dir)

if __name__ == "__main__":
    main()
