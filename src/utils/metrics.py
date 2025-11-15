import time
from functools import wraps
from typing import List, Tuple, Callable, Any
import numpy as np

def measure_latency(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs) -> Tuple[Any, float]:
        start = time.time()
        result = func(*args, **kwargs)
        latency = time.time() - start
        return result, latency
    return wrapper

def calculate_precision_at_k(retrieved_docs: List[str], relevant_docs: List[str], k: int = 3) -> float:
    retrieved_k = retrieved_docs[:k]
    relevant_retrieved = sum(1 for doc in retrieved_k if doc in relevant_docs)
    return relevant_retrieved / k if k > 0 else 0.0

def calculate_similarity_scores(query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
    query_norm = query_embedding / np.linalg.norm(query_embedding)
    docs_norm = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    scores = np.dot(docs_norm, query_norm)
    return scores

def format_latency(latency: float) -> str:
    if latency < 1:
        return f"{latency*1000:.2f}ms"
    return f"{latency:.2f}s"