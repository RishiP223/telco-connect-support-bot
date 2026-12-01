import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class Retriever:
    def __init__(self, index_dir=None):
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if index_dir is None:
            index_dir = os.path.join(project_dir, 'indexes')
        
        index_path = os.path.join(index_dir, 'faiss.index')
        chunks_path = os.path.join(index_dir, 'chunks.pkl')

        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            raise FileNotFoundError("FAISS index or chunks file not found. Please run ingest.py first.")

        print("Loading retriever resources...")
        # 1. Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # 2. Load text chunks
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)

        # 3. Load embedding model
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("Retriever initialized successfully.")

    def retrieve(self, query: str, k: int = 3):
        """
        Embeds the query, normalizes it, searches the FAISS index,
        and returns a list of dictionaries containing the text and the similarity score.
        """
        # Embed the query
        query_vector = self.model.encode([query])
        query_vector = np.array(query_vector).astype('float32')

        # Normalize query vector for cosine similarity (Inner Product)
        faiss.normalize_L2(query_vector)

        # Perform the search
        scores, indices = self.index.search(query_vector, k)

        results = []
        # scores and indices are arrays of shape (1, k)
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.chunks):
                continue
            results.append({
                'text': self.chunks[idx],
                'score': float(score)
            })
            
        return results

if __name__ == '__main__':
    # Simple test for retriever
    try:
        retriever = Retriever()
        test_query = "What happens if I miss my bill payment?"
        print(f"\nTesting retrieval for: '{test_query}'")
        docs = retriever.retrieve(test_query, k=2)
        for i, doc in enumerate(docs):
            print(f"\nResult {i+1} (Score: {doc['score']:.4f}):")
            print(doc['text'])
    except Exception as e:
        print(f"Error testing retriever: {e}")
