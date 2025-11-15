import numpy as np
import faiss
import pickle
from pathlib import Path
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from src.utils.config import EMBEDDING_MODEL, FAISS_INDEX_PATH, VECTOR_STORE_DIR
from src.utils.logger import setup_logger
from src.ingest import load_chunks

logger = setup_logger(__name__)

class EmbeddingManager:
    def __init__(self):
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None
        self.chunks = None
    
    def create_embeddings(self, chunks: List[Dict[str, str]]) -> np.ndarray:
        texts = [chunk["text"] for chunk in chunks]
        logger.info(f"Generating embeddings for {len(texts)} chunks")
        embeddings = self.model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        return embeddings
    
    def build_index(self, embeddings: np.ndarray):
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype('float32'))
        logger.info(f"Built FAISS index with {self.index.ntotal} vectors")
    
    def save_index(self, chunks: List[Dict[str, str]]):
        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(FAISS_INDEX_PATH))
        
        metadata_path = FAISS_INDEX_PATH.parent / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(chunks, f)
        
        logger.info(f"Saved index to {FAISS_INDEX_PATH}")
        logger.info(f"Saved metadata to {metadata_path}")
    
    def load_index(self):
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(f"FAISS index not found at {FAISS_INDEX_PATH}")
        
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        
        metadata_path = FAISS_INDEX_PATH.parent / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        logger.info(f"Loaded index with {self.index.ntotal} vectors")
        logger.info(f"Loaded {len(self.chunks)} chunk metadata")
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        if self.index is None:
            self.load_index()
        
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(score)
            results.append(chunk)
        
        return results

def main():
    logger.info("Starting embedding pipeline")
    
    chunks = load_chunks()
    embedder = EmbeddingManager()
    
    embeddings = embedder.create_embeddings(chunks)
    embedder.build_index(embeddings)
    embedder.save_index(chunks)
    
    logger.info("Embedding pipeline complete")
    logger.info(f"Stored {len(chunks)} vectors in FAISS index")

if __name__ == "__main__":
    main()