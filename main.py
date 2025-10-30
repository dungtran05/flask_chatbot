import os
import glob
import pickle
from typing import List
from pathlib import Path
import flask
from flask import render_template
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.neighbors import NearestNeighbors
import PyPDF2
from docx import Document
import google.generativeai as genai

# ================= CONFIG =================
DOCS_DIR = "docs"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDINGS_FILE = "embeddings.pkl"
METADATA_FILE = "metadata.pkl"
NN_MODEL_FILE = "nn_model.pkl"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 4
MODEL_NAME = "gemini-2.5-flash"  # hoặc gemini-1.5-pro

genai.configure(api_key="AIzaSyCn_r6tbs6W2HN2hXx4CE4F1RmDn0xf3ZY")

app = Flask(__name__)
encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)

# ========== READ FILES ==========
def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def read_pdf(path: str) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for p in reader.pages:
            try:
                text.append(p.extract_text() or "")
            except Exception:
                pass
    return "\n".join(text)

def read_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

# ========== LOAD DOCUMENTS ==========
def load_documents(dir_path: str) -> List[dict]:
    docs = []
    for path in glob.glob(os.path.join(dir_path, "*")):
        ext = Path(path).suffix.lower()
        content = ""
        if ext == ".txt":
            content = read_txt(path)
        elif ext == ".pdf":
            content = read_pdf(path)
        elif ext in [".doc", ".docx"]:
            content = read_docx(path)
        else:
            continue
        docs.append({"source": os.path.basename(path), "text": content})
    return docs

# ========== CHUNKING ==========
def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return [c for c in chunks if len(c) > 20]

# ========== BUILD INDEX ==========
def build_embeddings(docs: List[dict]):
    print("Splitting into chunks...")
    chunks = []
    metadata = []
    for d in docs:
        dchunks = chunk_text(d["text"])
        for i, c in enumerate(dchunks):
            chunks.append(c)
            metadata.append({"source": d["source"], "chunk_id": i, "text": c})
    print(f"Total chunks: {len(chunks)}")

    print("Encoding embeddings...")
    embeddings = encoder.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    nn = NearestNeighbors(n_neighbors=TOP_K, metric="cosine", algorithm="brute")
    nn.fit(embeddings)

    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(embeddings, f)
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(metadata, f)
    with open(NN_MODEL_FILE, "wb") as f:
        pickle.dump(nn, f)

    print("✅ Embeddings saved.")
    return embeddings, metadata, nn

def load_index():
    if os.path.exists(EMBEDDINGS_FILE) and os.path.exists(METADATA_FILE) and os.path.exists(NN_MODEL_FILE):
        with open(EMBEDDINGS_FILE, "rb") as f:
            embeddings = pickle.load(f)
        with open(METADATA_FILE, "rb") as f:
            metadata = pickle.load(f)
        with open(NN_MODEL_FILE, "rb") as f:
            nn = pickle.load(f)
        return embeddings, metadata, nn
    return None, None, None

def ensure_index():
    embeddings, metadata, nn = load_index()
    if embeddings is None:
        docs = load_documents(DOCS_DIR)
        if not docs:
            raise RuntimeError(f"No documents found in {DOCS_DIR} (supported: .txt, .pdf, .doc, .docx)")
        embeddings, metadata, nn = build_embeddings(docs)
    return embeddings, metadata, nn

embeddings, metadata, nn = ensure_index()

# ========== RETRIEVE ==========
def retrieve(query: str, top_k=TOP_K):
    q_emb = encoder.encode([query], convert_to_numpy=True)
    distances, indices = nn.kneighbors(q_emb, n_neighbors=top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        md = metadata[int(idx)]
        results.append({
            "score": float(dist),
            "source": md["source"],
            "text": md["text"][:400]
        })
    return results

# ========== PROMPT & GENERATE ==========
def build_prompt(query: str, retrieved: List[dict]):
    context = "\n\n---\n\n".join([f"Source: {r['source']}\nText: {r['text']}" for r in retrieved])
    return (
        "You are a helpful assistant. Use ONLY the context below to answer the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer clearly and concisely."
    )

def call_gemini(prompt: str):
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text.strip()

# ========== FLASK API ==========
@app.route("/chat", methods=["POST"])
def chat():
    query = request.form.get("query", "")
    if not query:
        return render_template("index.html", answer="⚠️ Bạn chưa nhập câu hỏi.")
    
    retrieved = retrieve(query)
    context = "\n\n---\n\n".join([f"Source: {r['source']}\n{r['text']}" for r in retrieved])
    prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer concisely and cite the source."
    answer = call_gemini(prompt)
    
    return render_template("index.html", query=query, answer=answer, retrieved=retrieved)

@app.route("/")
def index():
    return render_template("index.html")
@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if not file:
        return "⚠️ Không có file nào được tải lên.", 400

    ext = Path(file.filename).suffix.lower()
    if ext not in [".txt", ".pdf", ".docx", ".doc"]:
        return "⚠️ Chỉ hỗ trợ file .txt, .pdf, .docx, .doc", 400

    save_path = os.path.join(DOCS_DIR, file.filename)
    file.save(save_path)

    # rebuild embeddings
    docs = load_documents(DOCS_DIR)
    build_embeddings(docs)

    return f"✅ Đã tải lên và cập nhật tài liệu: {file.filename}"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
