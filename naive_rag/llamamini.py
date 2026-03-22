import fitz
from ebooklib import epub
from bs4 import BeautifulSoup

def load_pdf(path):
    doc = fitz.open(path)
    for page in doc:
        yield page.get_text()

def load_epub(path):
    book = epub.read_epub(path)
    for item in book.get_items():
        if item.get_type() == 9:
            soup = BeautifulSoup(item.get_content(), "html.parser")
            yield soup.get_text()


def chunk_stream(text_iter, chunk_size=1000, overlap=100):
    buffer = ""

    for text in text_iter:
        buffer += text

        while len(buffer) >= chunk_size:
            yield buffer[:chunk_size]
            buffer = buffer[chunk_size - overlap:]

    if buffer:
        yield buffer


from sentence_transformers import SentenceTransformer
import numpy as np

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(texts):
    emb = embed_model.encode(texts, show_progress_bar=False)
    return np.array(emb).astype("float16")  # 🔥 reduce memory



import faiss
import os
import pickle

class DiskVectorStore:
    def __init__(self, dim, index_path="index.faiss", meta_path="texts.pkl"):
        self.index_path = index_path
        self.meta_path = meta_path

        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                self.texts = pickle.load(f)
        else:
            self.index = faiss.IndexFlatL2(dim)
            self.texts = []

    def add(self, embeddings, texts):
        self.index.add(embeddings)
        self.texts.extend(texts)

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.texts, f)

    def search(self, query_embedding, k=3):
        D, I = self.index.search(query_embedding, k)
        return [self.texts[i] for i in I[0]]
    



import os
from tqdm import tqdm

def build_index(folder):
    store = None

    for file in tqdm(os.listdir(folder)):
        path = os.path.join(folder, file)

        if file.endswith(".pdf"):
            text_iter = load_pdf(path)
        elif file.endswith(".epub"):
            text_iter = load_epub(path)
        else:
            continue

        chunks = list(chunk_stream(text_iter))

        if not chunks:
            continue

        embeddings = embed(chunks)

        if store is None:
            store = DiskVectorStore(dim=embeddings.shape[1])

        store.add(embeddings, chunks)

        # Save incrementally (important!)
        store.save()

    return store



import requests

def query_llm(prompt):
    res = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3:mini",  # 🔥 low RAM model
            "prompt": prompt,
            "stream": False
        }
    )
    return res.json()["response"]



def ask(store, question):
    q_emb = embed([question])

    context = store.search(q_emb, k=3)
    context_text = "\n\n".join(context)

    prompt = f"""
Answer using ONLY the context.

Context:
{context_text}

Question: {question}
"""

    return query_llm(prompt)



if __name__ == "__main__":
    folder = "data"

    store = build_index(folder)

    while True:
        q = input("\nQ: ")
        if q == "exit":
            break

        print("\nA:", ask(store, q))
    
    

