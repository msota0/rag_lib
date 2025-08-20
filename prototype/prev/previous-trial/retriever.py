import faiss
import pickle
from sentence_transformers import SentenceTransformer

def load_index(index_path="faiss_index/index.faiss", meta_path="faiss_index/metadata.pkl"):
    # Load FAISS index
    index = faiss.read_index(index_path)
    print(f"Loaded FAISS index from {index_path}")

    # Load complete metadata (text + source)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)
    print(f"Loaded metadata from {meta_path}")

    return index, metadata

def retrieve(query, model_name="all-MiniLM-L6-v2", top_k=3):
    # Load model and index
    model = SentenceTransformer(model_name)
    index, metadata = load_index()

    # Encode query
    query_vector = model.encode([query])
    distances, indices = index.search(query_vector, top_k)

    print("\nTop Results:\n")
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        chunk_info = metadata[idx]
        print(f"Result {i+1} (Distance: {dist}):")
        print(f"Source: {chunk_info['source']}")
        print(f"Text: {chunk_info['text']}\n")

if __name__ == "__main__":
    query = input("Enter your query: ")
    retrieve(query)
