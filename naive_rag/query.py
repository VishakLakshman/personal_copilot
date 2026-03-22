import faiss
import pickle
import numpy as np
import requests

DB_PATH = "db/index.faiss"
META_PATH = "db/meta.pkl"

OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_CHAT_URL = "http://localhost:11434/api/generate"

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3"

def load_index():
    index = faiss.read_index(DB_PATH)
    with open(META_PATH, "rb") as f:
        data = pickle.load(f)
    return index, data["chunks"], data["meta"]

def embed_query(query):
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": query}
    )
    return np.array(response.json()["embedding"]).astype("float32")

def retrieve(query, index, chunks, meta, k=5):
    q_vec = embed_query(query)
    D, I = index.search(np.array([q_vec]), k)

    results = []
    for idx in I[0]:
        results.append((chunks[idx], meta[idx]))
    return results

def ask_llm(query, context_chunks):
    context_text = "\n\n".join(
        [f"[{c[1]['source']}]\n{c[0]}" for c in context_chunks]
    )

    prompt = f"""
You are a helpful assistant answering questions from a set of books.

Use ONLY the provided context.

Context:
{context_text}

Question:
{query}

Answer clearly and cite the source filenames.
"""

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]

def main():
    index, chunks, meta = load_index()

    while True:
        query = input("\nAsk: ")
        if query.lower() == "exit":
            break

        retrieved = retrieve(query, index, chunks, meta)
        answer = ask_llm(query, retrieved)

        print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()