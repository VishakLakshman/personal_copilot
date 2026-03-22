import os
import pickle
import faiss
import numpy as np
from tqdm import tqdm
from ebooklib import epub
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import ollama

# ======================
# CONFIG
# ======================
BOOKS_DIR = "data"
INDEX_FILE = "index.faiss"
META_FILE = "metadata.pkl"

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "mistral"  # via ollama

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5


# ======================
# EPUB PARSER
# ======================
def extract_text_from_epub(file_path):
    book = epub.read_epub(file_path)
    texts = []

    for item in book.get_items():
        if item.get_type() == 9:  # DOCUMENT
            soup = BeautifulSoup(item.get_body_content(), "html.parser")
            texts.append(soup.get_text())

    return "\n".join(texts)


# ======================
# TEXT CHUNKING
# ======================
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))

    return chunks


# ======================
# BUILD INDEX
# ======================
def build_index():
    print("Loading embedding model...")
    model = SentenceTransformer(EMBED_MODEL)

    all_chunks = []
    metadata = []

    print("Processing EPUBs...")
    for file in os.listdir(BOOKS_DIR):
        if file.endswith(".epub"):
            path = os.path.join(BOOKS_DIR, file)
            print(f"Reading {file}")

            text = extract_text_from_epub(path)
            chunks = chunk_text(text)

            for chunk in chunks:
                all_chunks.append(chunk)
                metadata.append({
                    "source": file,
                    "text": chunk
                })

    print("Embedding...")
    embeddings = model.encode(all_chunks, show_progress_bar=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    faiss.write_index(index, INDEX_FILE)

    with open(META_FILE, "wb") as f:
        pickle.dump(metadata, f)

    print("Index built successfully!")


# ======================
# LOAD INDEX
# ======================
def load_index():
    index = faiss.read_index(INDEX_FILE)

    with open(META_FILE, "rb") as f:
        metadata = pickle.load(f)

    model = SentenceTransformer(EMBED_MODEL)

    return index, metadata, model


# ======================
# RETRIEVE
# ======================
def retrieve(query, index, metadata, model, k=5):
    query_vec = model.encode([query])
    distances, indices = index.search(np.array(query_vec), k)

    results = []
    for idx in indices[0]:
        results.append(metadata[idx])

    return results


# ======================
# LOCAL LLM CALL
# ======================
def ask_llm(prompt):
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]


# ======================
# AGENTIC LOOP
# ======================
def agentic_rag(query, index, metadata, model):
    print("\n[Step 1] Initial retrieval...")
    docs = retrieve(query, index, metadata, model, TOP_K)

    context = "\n\n".join([d["text"] for d in docs])

    prompt = f"""
You are a helpful assistant.

Question:
{query}

Context:
{context}

Answer clearly using the context.
If the context is insufficient, say so.
"""

    answer = ask_llm(prompt)

    # Step 2: Self-reflection
    critique_prompt = f"""
Evaluate the answer below.

Question: {query}

Answer: {answer}

Is this answer complete and grounded in the context?
If not, suggest a better search query.
"""

    critique = ask_llm(critique_prompt)

    if "better search query" in critique.lower():
        print("\n[Step 2] Refining query...")

        new_query = ask_llm(f"Generate a better search query for: {query}")

        docs = retrieve(new_query, index, metadata, model, TOP_K)
        context = "\n\n".join([d["text"] for d in docs])

        final_prompt = f"""
Question: {query}

Improved Context:
{context}

Give a final, high-quality answer.
"""

        answer = ask_llm(final_prompt)

    return answer


# ======================
# CLI
# ======================
if __name__ == "__main__":
    if not os.path.exists(INDEX_FILE):
        build_index()

    index, metadata, model = load_index()

    print("\n📚 Local RAG Copilot Ready!\n")

    while True:
        query = input("Ask something (or 'exit'): ")
        if query.lower() == "exit":
            break

        answer = agentic_rag(query, index, metadata, model)
        print("\n🧠 Answer:\n", answer)