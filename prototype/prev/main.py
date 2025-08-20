import os
from pathlib import Path
import fitz  # PyMuPDF
import numpy as np
import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama  # ✅ NEW

# === Step 1: Load and parse PDFs ===
def load_all_pdfs(folder_path):
    all_text = []
    for file_path in Path(folder_path).glob("*.pdf"):
        doc = fitz.open(file_path)
        text = "\n".join([page.get_text() for page in doc])
        all_text.append(text)
    return "\n".join(all_text)

# === Step 2: Split text into chunks ===
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_text(text)

# === Step 3: Embed chunks using Sentence-BERT ===
def embed_chunks(chunks, model_name="all-MiniLM-L6-v2"):
    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    return embeddings

# === Step 4: Build FAISS index ===
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index

# === Step 5: Load Ollama model ===
def load_local_llm(model_name="llama3"):  # or "mistral", "phi3", etc.
    return Ollama(model=model_name)

# === Step 6: Ask questions ===
def ask_query(query, embedder, index, chunks, llm):
    query_embedding = embedder.encode([query])
    D, I = index.search(np.array(query_embedding), k=5)
    context = "\n\n".join([chunks[i] for i in I[0]])

    prompt = f"""You are a helpful assistant. Use the context below to answer the user's question.

Context:
{context}

Question: {query}

Answer:"""

    result = llm.invoke(prompt)
    return result.strip()

# === Main ===
if __name__ == "__main__":
    print("Loading documents...")
    text = load_all_pdfs("papers")
    chunks = chunk_text(text)

    print("Embedding chunks...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embed_chunks(chunks)

    print("Building vector store...")
    index = build_faiss_index(embeddings)

    print("Loading Ollama model...")
    llm = load_local_llm("llama3")  # or "mistral", "phi3", etc.

    print("\nReady! Ask anything about your documents.\n(Type 'exit' to quit)\n")

    while True:
        query = input("==> Your question: ")
        if query.lower() in {"exit", "quit"}:
            break
        answer = ask_query(query, embedder, index, chunks, llm)
        print(f"\n## Answer: {answer}\n")
