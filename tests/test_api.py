import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data
    assert "endpoints" in data

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "OK"
    assert "message" in data

def test_query_endpoint_valid():
    query_data = {
        "question": "What is the privacy policy?",
        "top_k": 3
    }
    response = client.post("/query", json=query_data)
    
    assert response.status_code == 200
    data = response.json()
    
    assert "query" in data
    assert "answer" in data
    assert "sources" in data
    assert "confidence" in data
    assert "retrieval_time" in data
    assert "generation_time" in data
    assert "total_time" in data
    
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert isinstance(data["sources"], list)
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0

def test_query_endpoint_empty_question():
    query_data = {
        "question": ""
    }
    response = client.post("/query", json=query_data)
    assert response.status_code == 422

def test_query_endpoint_multiple_queries():
    queries = [
        "What is the privacy policy?",
        "How does the company ensure AI fairness?",
        "What are the security measures?"
    ]
    
    for question in queries:
        query_data = {"question": question}
        response = client.post("/query", json=query_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["query"] == question
        assert len(data["answer"]) > 0
        print(f"\nQuery: {question}")
        print(f"Answer: {data['answer'][:100]}...")
        print(f"Sources: {', '.join(data['sources'])}")
        print(f"Confidence: {data['confidence']:.4f}")

def test_query_response_latency():
    query_data = {"question": "What is the privacy policy?"}
    response = client.post("/query", json=query_data)
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["total_time"] > 0
    assert data["retrieval_time"] > 0
    assert data["generation_time"] >= 0
    assert data["total_time"] >= data["retrieval_time"]
    
    print(f"\nLatency Metrics:")
    print(f"  Retrieval: {data['retrieval_time']:.3f}s")
    print(f"  Generation: {data['generation_time']:.3f}s")
    print(f"  Total: {data['total_time']:.3f}s")

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])