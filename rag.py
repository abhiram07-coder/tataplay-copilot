"""rag.py -- chunking, embedding store and retrieval over data/policies/ (shared by part_d4_rag.py and copilot.py).

Embedding backend: EMBEDDING_BACKEND=sentence-transformers (default, SentenceTransformerEmbeddingFunction) or
EMBEDDING_BACKEND=onnx (Chroma's built-in ONNXMiniLM_L6_V2; same all-MiniLM-L6-v2 model, no PyTorch needed).
"""
import glob
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
FALLBACK = "I don't have enough information to answer that."
GROUNDED_SYSTEM = ("POLICY ASSISTANT. You answer questions from Tata Play subscribers and staff. Answer using only the context "
                   "below. If the context does not contain the answer, say that you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def get_embedding_function():
    """Return the configured all-MiniLM-L6-v2 embedding function."""
    if os.environ.get("EMBEDDING_BACKEND", "sentence-transformers").lower() == "onnx":
        return embedding_functions.ONNXMiniLM_L6_V2()
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def chunk_text(text, size=400, overlap=60):
    """Fixed-size character chunks starting every size-overlap characters, while start + overlap < len(text)."""
    step, chunks, start = size - overlap, [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policies():
    """{file name: text} for the five policy files."""
    return {os.path.basename(p): open(p).read() for p in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt")))}


def build_collection(size=400, overlap=60, name=None):
    """Chunk every policy file and store the chunks in a fresh in-memory Chroma collection with cosine distance."""
    client = chromadb.Client()
    name = name or f"policies_{size}_{overlap}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, embedding_function=get_embedding_function(),
                                   configuration={"hnsw": {"space": "cosine"}})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}::{i}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(col, query, k=3):
    """Top-k chunks for a query as a list of {source, similarity (1 - cosine distance), text}."""
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def format_context(hits):
    """Each chunk preceded by [file name] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(col, question, threshold, k=3):
    """Grounded answer: fallback sentence without calling the model if the best similarity is below threshold."""
    hits = retrieve(col, question, k)
    if hits[0]["similarity"] < threshold:
        return FALLBACK, []
    user = f"CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}"
    reply = call_llm([{"role": "system", "content": GROUNDED_SYSTEM}, {"role": "user", "content": user}])
    return reply, [h["source"] for h in hits]


def answer_ungrounded(question):
    """Ungrounded baseline: no context, no threshold."""
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM}, {"role": "user", "content": question}])
