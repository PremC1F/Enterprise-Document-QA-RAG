import pytest
import json
from pathlib import Path
from src.retriever import Retriever
from src.utils.config import DATA_DIR

@pytest.fixture
def retriever():
    return Retriever()

@pytest.fixture
def sample_queries():
    queries_path = DATA_DIR / "sample_queries.json"
    if queries_path.exists():
        with open(queries_path, 'r') as f:
            return json.load(f)
    return [
        "What is the privacy policy?",
        "How does the company ensure AI fairness?",
        "What are the security measures?"
    ]

def test_retriever_initialization(retriever):
    assert retriever is not None
    assert retriever.embedder is not None
    assert retriever.embedder.index is not None

def test_search_query(retriever):
    query = "What is the privacy policy?"
    results = retriever.search_query(query, top_k=3)
    
    assert isinstance(results, list)
    assert len(results) <= 3
    
    if results:
        assert "text" in results[0]
        assert "source" in results[0]
        assert "score" in results[0]
        assert results[0]["score"] >= 0.0
        assert results[0]["score"] <= 1.0

def test_format_context(retriever):
    query = "What is the privacy policy?"
    results = retriever.search_query(query, top_k=2)
    
    if results:
        context = retriever.format_context(results)
        assert isinstance(context, str)
        assert len(context) > 0
        assert "Document" in context

def test_multiple_queries(retriever, sample_queries):
    for query in sample_queries[:3]:
        results = retriever.search_query(query, top_k=3)
        assert isinstance(results, list)
        print(f"\nQuery: {query}")
        for i, result in enumerate(results):
            print(f"  [{i+1}] {result['source']} - Score: {result['score']:.4f}")

def test_relevance_scores(retriever):
    query = "What is the privacy policy?"
    results = retriever.search_query(query, top_k=5)
    
    if len(results) > 1:
        for i in range(len(results) - 1):
            assert results[i]["score"] >= results[i+1]["score"], \
                "Results should be sorted by score in descending order"

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])