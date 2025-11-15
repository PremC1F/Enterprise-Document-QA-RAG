import time
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
from src.generator import AnswerGenerator
from src.utils.logger import setup_logger
from src.utils.metrics import format_latency

logger = setup_logger(__name__)
router = APIRouter()

generator = None

class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to answer", min_length=1)
    top_k: Optional[int] = Field(3, description="Number of documents to retrieve", ge=1, le=10)

class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[str]
    confidence: float
    retrieval_time: float
    generation_time: float
    total_time: float

class HealthResponse(BaseModel):
    status: str
    message: str

@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    global generator
    
    start_time = time.time()
    logger.info(f"Received query: {request.question}")
    
    try:
        if generator is None:
            logger.info("Initializing Answer Generator...")
            generator = AnswerGenerator()
        
        result = generator.generate_answer(request.question)
        
        latency = time.time() - start_time
        logger.info(f"Query processed in {format_latency(latency)}")
        logger.info(f"Confidence: {result['confidence']:.4f}")
        
        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            retrieval_time=result["retrieval_time"],
            generation_time=result["generation_time"],
            total_time=result["total_time"]
        )
    
    except Exception as e:
        logger.error(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="OK",
        message="Enterprise Document Q&A API is running"
    )

@router.get("/")
async def root():
    return {
        "message": "Enterprise Document Q&A System",
        "version": "1.0.0",
        "endpoints": {
            "POST /query": "Submit a question",
            "GET /health": "Check API health",
            "GET /docs": "API documentation"
        }
    }