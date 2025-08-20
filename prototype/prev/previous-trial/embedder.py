import os
import json
import pickle
from sentence_transformers import SentenceTransformer
import faiss

def load_chunks(input_path="docs/combined_text.json"):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = [item['text'] for item in data]
    metadata = [{"text": item['text'], "source": item['source']} for item in data]
    return chunks, metadata

def embed_chunks(chunks, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    print(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = model.encode(chunks, show_progress_bar=True)
    return embeddings

def save_index(embeddings, metadata, index_path="faiss_index/index.faiss", meta_path="faiss_index/metadata.pkl"):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save FAISS index
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to {index_path}")

    # Save complete metadata (text + source)
    with open(meta_path, "wb") as f:
        pickle.dump(metadata, f)
    print(f"Metadata saved to {meta_path}")

if __name__ == "__main__":
    chunks, metadata = load_chunks()
    embeddings = embed_chunks(chunks)
    save_index(embeddings, metadata)
