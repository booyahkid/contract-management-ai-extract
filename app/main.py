from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import ask, ingest, extract, chroma_routes, enhanced_chroma_routes

app = FastAPI(
    title="AI Contract RAG Service",
    description="Contract extraction and RAG-based chat service with ChromaDB support",
    version="2.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(extract.router, prefix="/api", tags=["extraction"])
app.include_router(ingest.router, prefix="/api", tags=["ingestion"])
app.include_router(ask.router, prefix="/api", tags=["chat"])
app.include_router(chroma_routes.router, prefix="/api", tags=["chromadb"])
app.include_router(enhanced_chroma_routes.router, prefix="/api/chroma", tags=["enhanced-chromadb"])

@app.get("/")
async def root():
    return {
        "service": "AI Contract RAG Service",
        "status": "running",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "extract": "/api/extract",
            "ingest": "/api/ingest",
            "chat": "/api/ask",
            "chromadb": "/api/chroma",
            "enhanced_crud": "/api/chroma/contracts",
            "sync_status": "/api/chroma/sync/status",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Comprehensive health check"""
    from .services.ollama import OllamaService
    from .services.vector_store import VectorStore
    from .services.chroma_store import ChromaVectorStore
    
    ollama = OllamaService()
    chroma_store = ChromaVectorStore()
    
    # Check PostgreSQL vector store but don't fail if unavailable
    vector_db_status = "unavailable"
    try:
        vector_store = VectorStore()
        vector_db_status = await vector_store.async_health_check()
    except Exception as e:
        vector_db_status = {"status": "disabled", "reason": "PostgreSQL vector tables removed"}
    
    health_status = {
        "status": "healthy",
        "services": {
            "ollama": await ollama.health_check(),
            "vector_db": vector_db_status,
            "chromadb": await chroma_store.health_check(),
            "ocr": "available",
            "pdf_converter": "available"
        }
    }
    
    return health_status

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)