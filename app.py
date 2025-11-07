"""
ENTERPRISE RAG FastAPI Application
✅ Hybrid Retrieval (BM25 + Vector + RRF)
✅ Intent-Based Query Routing
✅ Cross-Encoder Reranking
✅ Multi-File Support with Incremental Append
✅ Production-Ready
"""

import os
import shutil
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager
from collections import defaultdict

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from loguru import logger

from config import settings
from src.data_loader import EnhancedDocumentLoader
from src.search import EnterpriseRAGSearch
from src.vectorstore import ProductionVectorStore


# ==================== LOGGING SETUP ====================

logger.add(
    settings.LOG_FILE,
    rotation=settings.LOG_ROTATION,
    retention=settings.LOG_RETENTION,
    level=settings.LOG_LEVEL,
    format=settings.LOG_FORMAT
)


# ==================== GLOBAL STATE ====================

document_loader = EnhancedDocumentLoader()
vectorstore: Optional[ProductionVectorStore] = None
rag_search: Optional[EnterpriseRAGSearch] = None


# ==================== LIFESPAN ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management"""
    
    # STARTUP
    logger.info("=" * 80)
    logger.info(f"🚀 Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info("=" * 80)
    logger.info(f"📊 Configuration:")
    logger.info(f"  • Embedding: {settings.EMBEDDING_MODEL}")
    logger.info(f"  • LLM: {settings.LLM_PROVIDER}/{settings.LLM_MODEL}")
    logger.info(f"  • Chunk size: {settings.CHUNK_SIZE}")
    logger.info(f"  • Top-K: {settings.TOP_K_RETRIEVAL}")
    logger.info("=" * 80)
    
    try:
        _init_rag_system()
        logger.success("✅ RAG system initialized")
    except Exception as e:
        logger.warning(f"⚠️ RAG init failed: {e}")
    
    yield  # Server runs here
    
    # SHUTDOWN
    logger.info("=" * 80)
    logger.info("🛑 Shutting down...")
    logger.info("=" * 80)
    
    if vectorstore:
        try:
            vectorstore.save()
            logger.success("✅ Vector store saved")
        except Exception as e:
            logger.error(f"❌ Save failed: {e}")


# ==================== INITIALIZATION ====================

def _init_rag_system():
    """Initialize RAG system components"""
    
    global vectorstore, rag_search
    
    logger.info("🔧 Initializing RAG components...")
    
    # Initialize vector store
    vectorstore = ProductionVectorStore(
        persist_dir=settings.PERSIST_DIRECTORY,
        embedding_model=settings.EMBEDDING_MODEL
    )
    logger.success("✅ Vector store initialized")
    
    # Initialize LLM client
    llm_client = _init_llm_client()
    
    # Initialize RAG search
    rag_search = EnterpriseRAGSearch(
        vectorstore=vectorstore,
        embedding_model=settings.EMBEDDING_MODEL,
        llm_client=llm_client,
        llm_model=settings.LLM_MODEL,
        llm_provider=settings.LLM_PROVIDER
    )
    
    # Build indexes if data exists
    if vectorstore.chunks:
        rag_search.build_indexes(vectorstore.chunks)
        logger.success("✅ Indexes built")
    
    logger.success("✅ RAG system ready")


def _init_llm_client():
    """Initialize LLM client based on provider"""
    
    provider = settings.LLM_PROVIDER.lower()
    
    if provider == "groq":
        from groq import Groq
        return Groq(api_key=os.getenv("GROQ_API_KEY"))
    elif provider == "openai":
        from openai import OpenAI
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    elif provider == "google":
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        return genai
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


# ==================== FASTAPI APP ====================

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Enterprise RAG - Hybrid Retrieval + Intent Analysis + Reranking",
    docs_url=f"{settings.API_PREFIX}/docs",
    redoc_url=f"{settings.API_PREFIX}/redoc",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================== DATA MODELS ====================

class QueryRequest(BaseModel):
    """Simple query - no filters needed"""
    query: str = Field(..., description="Your question", min_length=1, max_length=1000)
    top_k: Optional[int] = Field(5, description="Number of results", ge=1, le=20)


class SourceInfo(BaseModel):
    """Source attribution"""
    filename: str
    file_id: str
    chunks_used: int
    avg_score: float
    chunk_previews: List[str]


class QueryResponse(BaseModel):
    """Complete query response with sources"""
    answer: str
    query: str
    intent: Dict[str, Any]
    primary_source: Optional[SourceInfo]
    supporting_sources: Optional[List[SourceInfo]]
    confidence: float
    num_sources: int
    processing_time_ms: float
    timestamp: str


class UploadResponse(BaseModel):
    """File upload response"""
    status: str
    num_files: int
    files_processed: List[str]
    file_info: Dict[str, Dict[str, Any]]
    total_chunks: int
    message: str


class HealthResponse(BaseModel):
    """Health check"""
    status: str
    version: str
    is_ready: bool
    indexed_files: int
    total_chunks: int
    timestamp: str


class FileListResponse(BaseModel):
    """List of files"""
    status: str
    total_files: int
    files: List[Dict[str, Any]]


# ==================== UTILITY FUNCTIONS ====================

def generate_file_id(filename: str, file_size: int) -> str:
    """Generate unique file ID"""
    return hashlib.md5(f"{filename}_{file_size}".encode()).hexdigest()[:12]


async def save_upload_file(upload_file: UploadFile) -> Path:
    """Save uploaded file"""
    
    upload_dir = Path(settings.UPLOAD_DIRECTORY)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / upload_file.filename
    
    try:
        with open(file_path, "wb") as buffer:
            content = await upload_file.read()
            buffer.write(content)
        logger.info(f"📁 File saved: {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"Save failed: {e}")
        raise HTTPException(status_code=500, detail=f"Save failed: {str(e)}")


def extract_file_metadata(file_path: Path) -> Dict[str, Any]:
    """Extract file metadata"""
    
    file_size = file_path.stat().st_size
    file_id = generate_file_id(file_path.name, file_size)
    
    return {
        "filename": file_path.name,
        "file_id": file_id,
        "file_type": file_path.suffix.lower(),
        "file_size": file_size,
        "upload_timestamp": datetime.now().isoformat()
    }


def _convert_source_info(file_stat: Dict) -> SourceInfo:
    """Convert file stats to SourceInfo"""
    
    return SourceInfo(
        filename=file_stat['filename'],
        file_id=file_stat['file_id'],
        chunks_used=file_stat['chunks_used'],
        avg_score=file_stat['avg_score'],
        chunk_previews=file_stat['chunk_previews']
    )


# ==================== ENDPOINTS ====================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "🚀 Enterprise RAG Service",
        "version": settings.APP_VERSION,
        "status": "operational",
        "docs": f"{settings.API_PREFIX}/docs"
    }


@app.get(f"{settings.API_PREFIX}/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check"""
    
    try:
        is_ready = vectorstore is not None and vectorstore.index is not None
        num_chunks = len(vectorstore.chunks) if vectorstore else 0
        num_files = len(vectorstore.file_registry) if vectorstore else 0
        
        return HealthResponse(
            status="initializing" if not is_ready else "ready",
            version=settings.APP_VERSION,
            is_ready=is_ready,
            indexed_files=num_files,
            total_chunks=num_chunks,
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(f"{settings.API_PREFIX}/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(files: List[UploadFile] = File(...)):
    """Upload and index documents"""
    
    global rag_search
    
    if not vectorstore:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    logger.info(f"📤 Uploading {len(files)} files...")
    
    try:
        file_info = {}
        all_documents = []
        
        # Save and load all files
        for upload_file in files:
            # Validate extension
            ext = Path(upload_file.filename).suffix.lower().lstrip('.')
            if ext not in settings.ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported format: {ext}"
                )
            
            # Save file
            file_path = await save_upload_file(upload_file)
            
            # Extract metadata
            metadata = extract_file_metadata(file_path)
            
            # Load document
            documents = document_loader.load_from_file(file_path)
            
            # Add metadata to all chunks
            for doc in documents:
                doc.metadata.update(metadata)
            
            all_documents.extend(documents)
            
            file_info[metadata['file_id']] = {
                "filename": metadata['filename'],
                "file_type": metadata['file_type'],
                "file_size": metadata['file_size'],
                "uploaded_at": metadata['upload_timestamp'],
                "num_documents": len(documents)
            }
        
        # Add to vector store (INCREMENTAL APPEND)
        if vectorstore.index is None:
            # First time - build
            stats = vectorstore.build_from_documents(all_documents)
            logger.info(f"Built new index: {stats}")
        else:
            # Append to existing
            stats = vectorstore.add_documents(all_documents)
            logger.info(f"Added to index: {stats}")
        
        # Rebuild RAG indexes
        if vectorstore.chunks:
            rag_search.build_indexes(vectorstore.chunks)
        
        # Calculate total chunks
        total_chunks = len(vectorstore.chunks)
        
        logger.success(f"✅ Uploaded {len(files)} files")
        
        return UploadResponse(
            status="success",
            num_files=len(files),
            files_processed=[f.filename for f in files],
            file_info=file_info,
            total_chunks=total_chunks,
            message=f"✅ Uploaded {len(files)} file(s) with {total_chunks} total chunks"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(f"{settings.API_PREFIX}/query", response_model=QueryResponse, tags=["Query"])
async def query_documents(request: QueryRequest):
    """Query RAG system"""
    
    if not rag_search:
        raise HTTPException(status_code=503, detail="RAG not initialized")
    
    logger.info(f"🔍 Query: '{request.query}'")
    
    try:
        # Execute RAG search
        result = rag_search.search_and_answer(
            query=request.query,
            top_k=request.top_k or settings.TOP_K_RETRIEVAL,
            include_sources=True
        )
        
        # Format response
        primary_source = None
        supporting_sources = []
        
        if result.get('primary_source'):
            primary_source = _convert_source_info(result['primary_source'])
        
        if result.get('supporting_sources'):
            supporting_sources = [
                _convert_source_info(s) for s in result['supporting_sources']
            ]
        
        response = QueryResponse(
            answer=result['answer'],
            query=result['query'],
            intent=result['intent'],
            primary_source=primary_source,
            supporting_sources=supporting_sources if supporting_sources else None,
            confidence=result['confidence'],
            num_sources=result['num_sources'],
            processing_time_ms=result['processing_time_ms'],
            timestamp=result['timestamp']
        )
        
        logger.success(f"✅ Query completed")
        return response
    
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(f"{settings.API_PREFIX}/files", response_model=FileListResponse, tags=["Documents"])
async def list_files():
    """List indexed files"""
    
    if not vectorstore:
        return FileListResponse(status="success", total_files=0, files=[])
    
    try:
        files_list = []
        
        for file_id, file_info in vectorstore.file_registry.items():
            files_list.append({
                "file_id": file_id,
                "filename": file_info['filename'],
                "file_type": file_info['file_type'],
                "chunk_count": len(file_info['chunk_indices']),
                "upload_timestamp": file_info['uploaded_at']
            })
        
        logger.success(f"📁 Listed {len(files_list)} files")
        
        return FileListResponse(
            status="success",
            total_files=len(files_list),
            files=files_list
        )
    
    except Exception as e:
        logger.error(f"List failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete(f"{settings.API_PREFIX}/files/{{file_id}}", tags=["Documents"])
async def delete_file(file_id: str):
    """Delete file and its chunks"""
    
    if not vectorstore:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    
    try:
        if file_id not in vectorstore.file_registry:
            raise HTTPException(status_code=404, detail=f"File not found: {file_id}")
        
        file_info = vectorstore.file_registry[file_id]
        indices = file_info['chunk_indices']
        
        logger.info(f"🗑️ Deleting {file_info['filename']} ({len(indices)} chunks)")
        
        # Remove chunks
        vectorstore.remove_chunks(indices)
        
        logger.success(f"✅ File deleted")
        
        return {
            "status": "success",
            "file_id": file_id,
            "filename": file_info['filename'],
            "chunks_removed": len(indices)
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(f"{settings.API_PREFIX}/clear", tags=["Management"])
async def clear_knowledge_base():
    """Clear entire knowledge base"""
    
    global vectorstore
    
    try:
        logger.warning("🗑️ Clearing knowledge base...")
        
        if vectorstore:
            vectorstore.clear()
        
        # Delete persist directory
        persist_path = Path(settings.PERSIST_DIRECTORY)
        if persist_path.exists():
            shutil.rmtree(persist_path)
            persist_path.mkdir(parents=True, exist_ok=True)
        
        logger.success("✅ Knowledge base cleared")
        
        return {
            "status": "success",
            "message": "Knowledge base cleared"
        }
    
    except Exception as e:
        logger.error(f"Clear failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== ENTRY POINT ====================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )
