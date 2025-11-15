from typing import List, Dict
from src.embedder import EmbeddingManager
from src.utils.config import TOP_K_RETRIEVAL, MIN_RELEVANCE_SCORE
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Retriever:
    def __init__(self):
        self.embedder = EmbeddingManager()
        self.embedder.load_index()
    
    def search_query(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> List[Dict]:
        logger.info(f"Searching for query: {query[:50]}...")
        results = self.embedder.search(query, top_k)
        
        filtered_results = [
            r for r in results 
            if r["score"] >= MIN_RELEVANCE_SCORE
        ]
        
        logger.info(f"Found {len(filtered_results)} relevant results (score >= {MIN_RELEVANCE_SCORE})")
        
        for i, result in enumerate(filtered_results):
            logger.info(f"Result {i+1}: {result['source']} [score={result['score']:.4f}]")
        
        return filtered_results
    
    def format_context(self, results: List[Dict]) -> str:
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(
                f"[Document {i+1}: {result['source']}]\n{result['text']}"
            )
        return "\n\n".join(context_parts)

if __name__ == "__main__":
    retriever = Retriever()
    
    test_queries = [
        "What is the privacy policy?",
        "How does the company ensure AI fairness?",
        "What are the security measures?"
    ]
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        results = retriever.search_query(query)
        
        for i, result in enumerate(results):
            print(f"\n[Result {i+1}] {result['source']} (Score: {result['score']:.4f})")
            print(f"{result['text'][:200]}...")