import time
from typing import Dict, List
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from src.retriever import Retriever
from src.utils.config import LLM_MODEL, MAX_CONTEXT_LENGTH, TEMPERATURE, MAX_ANSWER_LENGTH
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class AnswerGenerator:
    def __init__(self):
        logger.info(f"Loading LLM model: {LLM_MODEL}")
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(LLM_MODEL)
        self.retriever = Retriever()
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def build_prompt(self, query: str, context: str) -> str:
        prompt = f"""You are a helpful AI assistant that answers questions based on the provided context.

Context:
{context}

Question: {query}

Answer: Based on the context provided, """
        return prompt
    
    def generate_answer(self, query: str) -> Dict:
        start_time = time.time()
        
        retrieval_start = time.time()
        results = self.retriever.search_query(query)
        retrieval_time = time.time() - retrieval_start
        
        if not results:
            return {
                "query": query,
                "answer": "I couldn't find relevant information to answer your question.",
                "context": [],
                "sources": [],
                "confidence": 0.0,
                "retrieval_time": retrieval_time,
                "generation_time": 0.0,
                "total_time": time.time() - start_time
            }
        
        context = self.retriever.format_context(results)
        prompt = self.build_prompt(query, context)
        
        generation_start = time.time()
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT_LENGTH)
        
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=MAX_ANSWER_LENGTH,
                temperature=TEMPERATURE,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = full_response[len(prompt):].strip()
        
        if not answer:
            answer = "I can provide information based on the retrieved context, but need more specific guidance on what aspect you'd like to know about."
        
        generation_time = time.time() - generation_start
        total_time = time.time() - start_time
        
        avg_score = sum(r["score"] for r in results) / len(results)
        
        return {
            "query": query,
            "answer": answer,
            "context": [r["text"] for r in results],
            "sources": [r["source"] for r in results],
            "confidence": float(avg_score),
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": total_time
        }

if __name__ == "__main__":
    generator = AnswerGenerator()
    
    test_queries = [
        "What is the privacy policy?",
        "How does the company ensure AI fairness?",
    ]
    
    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        
        result = generator.generate_answer(query)
        
        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources: {', '.join(result['sources'])}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Retrieval Time: {result['retrieval_time']:.3f}s")
        print(f"Generation Time: {result['generation_time']:.3f}s")
        print(f"Total Time: {result['total_time']:.3f}s")