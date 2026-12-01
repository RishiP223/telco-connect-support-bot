import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

def main():
    # Define paths
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    faq_path = os.path.join(project_dir, 'knowledge', 'company_faq.txt')
    index_dir = os.path.join(project_dir, 'indexes')
    index_path = os.path.join(index_dir, 'faiss.index')
    chunks_path = os.path.join(index_dir, 'chunks.pkl')

    print("Starting ingestion process...")

    # Ensure index directory exists
    os.makedirs(index_dir, exist_ok=True)

    # 1. Read FAQs
    if not os.path.exists(faq_path):
        print(f"Error: FAQ file not found at {faq_path}")
        return

    with open(faq_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 2. Chunk by double newline (paragraph-based chunking)
    raw_chunks = content.strip().split('\n\n')
    chunks = [chunk.strip() for chunk in raw_chunks if chunk.strip()]
    
    print(f"Loaded {len(chunks)} text chunks from FAQ file.")

    # 3. Load embedding model
    print("Loading SentenceTransformer model ('sentence-transformers/all-MiniLM-L6-v2')...")
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    # 4. Generate embeddings
    print("Generating embeddings for chunks...")
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')

    # 5. Normalize embeddings for cosine similarity (Inner Product) search
    faiss.normalize_L2(embeddings)

    # 6. Initialize and populate FAISS index
    dimension = embeddings.shape[1]
    print(f"Initializing FAISS index with dimension {dimension}...")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    # 7. Save index and chunks
    print(f"Saving FAISS index to {index_path}...")
    faiss.write_index(index, index_path)

    print(f"Saving chunks metadata to {chunks_path}...")
    with open(chunks_path, 'wb') as f:
        pickle.dump(chunks, f)

    print("Ingestion completed successfully!")

if __name__ == '__main__':
    main()
