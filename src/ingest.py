import fitz
import pickle
from pathlib import Path
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.config import (
    RAW_DOCS_DIR, INTERNAL_DOCS_DIR, PROCESSED_DOCS_PATH,
    CHUNK_SIZE, CHUNK_OVERLAP
)
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

def load_pdf(file_path: Path) -> str:
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def load_text_file(file_path: Path) -> str:
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def load_documents() -> List[Dict[str, str]]:
    documents = []
    
    for pdf_path in RAW_DOCS_DIR.glob("*.pdf"):
        logger.info(f"Loading PDF: {pdf_path.name}")
        text = load_pdf(pdf_path)
        documents.append({
            "content": text,
            "source": pdf_path.name,
            "type": "pdf"
        })
    
    for txt_path in INTERNAL_DOCS_DIR.glob("*.txt"):
        logger.info(f"Loading text file: {txt_path.name}")
        text = load_text_file(txt_path)
        documents.append({
            "content": text,
            "source": txt_path.name,
            "type": "text"
        })
    
    logger.info(f"Loaded {len(documents)} documents")
    return documents

def chunk_documents(documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    
    chunks = []
    chunk_id = 0
    
    for doc in documents:
        doc_chunks = text_splitter.split_text(doc["content"])
        for chunk_text in doc_chunks:
            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "source": doc["source"],
                "type": doc["type"]
            })
            chunk_id += 1
    
    logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents")
    return chunks

def save_chunks(chunks: List[Dict[str, str]]):
    PROCESSED_DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DOCS_PATH, 'wb') as f:
        pickle.dump(chunks, f)
    logger.info(f"Saved chunks to {PROCESSED_DOCS_PATH}")

def load_chunks() -> List[Dict[str, str]]:
    if not PROCESSED_DOCS_PATH.exists():
        raise FileNotFoundError(f"Processed docs not found at {PROCESSED_DOCS_PATH}")
    with open(PROCESSED_DOCS_PATH, 'rb') as f:
        chunks = pickle.load(f)
    logger.info(f"Loaded {len(chunks)} chunks")
    return chunks

if __name__ == "__main__":
    logger.info("Starting document ingestion pipeline")
    documents = load_documents()
    chunks = chunk_documents(documents)
    save_chunks(chunks)
    logger.info("Document ingestion complete")