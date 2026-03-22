import os
import faiss
import pickle
import numpy as np
import requests

DATA_DIR = "data/"
DB_PATH = "db/index.faiss"
META_PATH = "db/meta.pkl"

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"

def load_books():
    texts = []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".txt"):
            with open(os.path.join(DATA_DIR, file), "r", encoding="utf-8") as f:
                texts.append((file, f.read()))
    return texts

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def embed(text):
    response = requests.post(
        OLLAMA_URL,
        json={"model": EMBED_MODEL, "prompt": text}
    )
    return response.json()["embedding"]

def main():
    books = load_books()

    all_chunks = []
    metadata = []

    for filename, book in books:
        chunks = chunk_text(book)
        for c in chunks:
            all_chunks.append(c)
            metadata.append({"source": filename})

    print(f"Total chunks: {len(all_chunks)}")

    embeddings = []
    for i, chunk in enumerate(all_chunks):
        if i % 50 == 0:
            print(f"Embedding {i}/{len(all_chunks)}")
        embeddings.append(embed(chunk))

    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    os.makedirs("db", exist_ok=True)
    faiss.write_index(index, DB_PATH)

    with open(META_PATH, "wb") as f:
        pickle.dump({"chunks": all_chunks, "meta": metadata}, f)

    print("✅ Index built locally!")

if __name__ == "__main__":
    main()