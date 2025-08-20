import faiss
import pickle
from sentence_transformers import SentenceTransformer
import openai

# Configure OpenAI-compatible local LLM (Ollama)
openai.api_key = "ollama"
openai.api_base = "http://localhost:11434/v1"

def run_local_llm(prompt, model_name="mistral"):
    response = openai.ChatCompletion.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content.strip()

def load_index(index_path="faiss_index/index.faiss", meta_path="faiss_index/metadata.pkl"):
    # Load FAISS index
    index = faiss.read_index(index_path)
    print(f"Loaded FAISS index from {index_path}")

    # Load metadata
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

    results = []
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        chunk_info = metadata[idx]
        results.append((chunk_info['text'], chunk_info['source'], dist))
    return results

def generate_answer(query, retrieved_chunks):
    # Construct the prompt for the LLM
    context = "\n\n".join([f"Source: {source}\nText: {text}" for text, source, _ in retrieved_chunks])
    prompt = f"""
You are an assistant that answers user queries using the given context. Answer the question using only the information below.

Context:
{context}

Question:
{query}

Answer:
"""
    return run_local_llm(prompt)

if __name__ == "__main__":
    query = input("Enter your query: ")
    retrieved_chunks = retrieve(query)

    print("\nTop Retrieved Chunks:")
    for text, source, dist in retrieved_chunks:
        print(f"Source: {source}, Distance: {dist}\n{text[:200]}...\n")

    final_answer = generate_answer(query, retrieved_chunks)
    print("\nFinal Answer:")
    print(final_answer)
