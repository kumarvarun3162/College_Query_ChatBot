"""
app.py - Flask backend for college query resolver chatbot.

Endpoints:
 - GET /            -> serves frontend (if using Flask static folder)
 - POST /api/query  -> JSON: {"question": "...", "top_k": 5}
                     -> returns JSON: {"answer": "...", "sources": [...], "raw_retrievals": [...]}
"""

import os
import json
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

INDEX_DIR = os.environ.get("INDEX_DIR", "index_dir")
MODEL_NAME = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
GEN_MODEL = os.environ.get("GEN_MODEL", "google/flan-t5-base")  # adjust if you want a different model

app = Flask(__name__, static_folder="static", static_url_path="/")
CORS(app)

# Load metadata and faiss index
meta_path = os.path.join(INDEX_DIR, "metadata.json")
index_path = os.path.join(INDEX_DIR, "faiss.index")

if not os.path.exists(meta_path) or not os.path.exists(index_path):
    raise RuntimeError(f"Index not found in {INDEX_DIR}. Run build_index.py first and put files there.")

with open(meta_path, "r", encoding="utf-8") as f:
    metadata = json.load(f)
chunks = metadata["chunks"]

print("Loading embedding model:", MODEL_NAME)
embed_model = SentenceTransformer(MODEL_NAME)

print("Loading Faiss index from", index_path)
index = faiss.read_index(index_path)

# Prepare generator
generator = None
tokenizer = None
device = 0 if torch.cuda.is_available() else -1
try:
    print("Loading generator model (this may take a while):", GEN_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    gen_model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL)
    if torch.cuda.is_available():
        gen_model = gen_model.to("cuda")
    generator = pipeline("text2text-generation", model=gen_model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)
    print("Generator loaded.")
except Exception as e:
    print("Could not load generator model:", e)
    print("Falling back to extractive answers only.")

def retrieve(question, top_k=5):
    q_emb = embed_model.encode([question], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb.astype("float32"), top_k)
    results = []
    for score, idx in zip(D[0].tolist(), I[0].tolist()):
        results.append({"score": float(score), "text": chunks[idx], "index": int(idx)})
    return results

def synthesize_answer(question, contexts):
    """
    contexts: list of strings (retrieved chunks)
    If generator is available, build a prompt and generate an answer.
    Otherwise, return concatenated contexts.
    """
    if generator:
        # Build a prompt instructing the model
        ctx_text = "\n\n---\n\n".join(contexts)
        prompt = f"You are a helpful college assistant. Use ONLY the provided context to answer the question.\n\nContext:\n{ctx_text}\n\nQuestion: {question}\n\nAnswer concisely and cite relevant context indexes with [source #]. If you don't know, say you don't know."
        try:
            out = generator(prompt, max_length=512, do_sample=False)[0]["generated_text"]
            return out
        except Exception as e:
            print("Generation error:", e)
            return "Sorry — I couldn't generate a detailed answer. Here's the retrieved information:\n\n" + ctx_text
    else:
        # Simple extractive answer: join top contexts with separators
        return "Retrieved information:\n\n" + "\n\n---\n\n".join(contexts)

@app.route("/api/query", methods=["POST"])
def api_query():
    data = request.get_json(force=True)
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400
    top_k = int(data.get("top_k", 5))
    retrieved = retrieve(question, top_k=top_k)
    contexts = [r["text"] for r in retrieved]
    answer = synthesize_answer(question, contexts)
    return jsonify({
        "answer": answer,
        "sources": [{"index": r["index"], "score": r["score"]} for r in retrieved],
        "raw_retrievals": retrieved
    })

# Serve frontend static files (index.html in /static)
@app.route("/", methods=["GET"])
def serve_frontend():
    return send_from_directory(app.static_folder, "index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
