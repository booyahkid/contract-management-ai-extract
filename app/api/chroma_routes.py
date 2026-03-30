"""
ChromaDB API endpoints for contract management
"""
from fastapi import APIRouter, HTTPException, Query
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from ..services.chroma_store import ChromaVectorStore
import uuid

router = APIRouter(prefix="/chroma", tags=["ChromaDB"])

# Request models
class ContractIngestRequest(BaseModel):
    text: str
    metadata: Dict[str, Any]
    document_id: Optional[str] = None

class BatchIngestRequest(BaseModel):
    documents: List[Dict[str, Any]]

# Global ChromaDB instance
chroma_store = None

async def get_chroma_store():
    """Get or create ChromaVectorStore instance"""
    global chroma_store
    if chroma_store is None:
        chroma_store = ChromaVectorStore()
    return chroma_store

@router.get("/health")
async def health_check():
    """Check ChromaDB health status"""
    try:
        store = await get_chroma_store()
        is_healthy = await store.health_check()
        stats = await store.get_stats()
        
        return {
            "status": "healthy" if is_healthy else "unhealthy",
            "database": "ChromaDB Local",
            "collection": stats.get("collection_name"),
            "document_count": stats.get("total_embeddings", 0),
            "database_path": stats.get("database_path")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ChromaDB health check failed: {str(e)}")

@router.get("/stats")
async def get_statistics():
    """Get ChromaDB statistics"""
    try:
        store = await get_chroma_store()
        stats = await store.get_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

@router.post("/ingest")
async def ingest_contract(
    text: str,
    metadata: Dict[str, Any],
    document_id: Optional[str] = None
):
    """Ingest a single contract into ChromaDB"""
    try:
        store = await get_chroma_store()
        
        # Generate ID if not provided
        if document_id is None:
            import uuid
            document_id = str(uuid.uuid4())
        
        # Add document to ChromaDB
        success = await store.add_documents(
            texts=[text],
            metadatas=[metadata],
            ids=[document_id]
        )
        
        if success:
            return {
                "message": "Document ingested successfully",
                "document_id": document_id,
                "metadata": metadata,
                "text_length": len(text)
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to ingest document")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@router.post("/ingest-chroma")
async def ingest_contract_from_be(request: ContractIngestRequest):
    """
    Ingest contract data from Backend into ChromaDB for RAG
    This endpoint is specifically for Backend integration
    """
    try:
        store = await get_chroma_store()
        
        # Generate document ID based on contract metadata
        contract_number = request.metadata.get("contract_number", "unknown")
        document_id = f"contract_{contract_number}_{uuid.uuid4().hex[:8]}"
        
        # Add document to ChromaDB
        success = await store.add_documents(
            texts=[request.text],
            metadatas=[request.metadata],
            ids=[document_id]
        )
        
        if success:
            return {
                "success": True,
                "message": "Contract added to RAG system",
                "document_id": document_id,
                "contract_number": contract_number,
                "metadata": request.metadata,
                "text_length": len(request.text),
                "ingestion_timestamp": request.metadata.get("ingestion_date")
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to ingest contract")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Contract ingestion failed: {str(e)}")

@router.post("/ingest/batch")
async def ingest_contracts_batch(
    documents: List[Dict[str, Any]]
):
    """Ingest multiple contracts into ChromaDB"""
    try:
        store = await get_chroma_store()
        
        texts = []
        metadatas = []
        ids = []
        
        for doc in documents:
            texts.append(doc["text"])
            metadatas.append(doc["metadata"])
            
            # Generate ID if not provided
            doc_id = doc.get("id")
            if doc_id is None:
                import uuid
                doc_id = str(uuid.uuid4())
            ids.append(doc_id)
        
        # Add documents to ChromaDB
        success = await store.add_documents(texts, metadatas, ids)
        
        if success:
            return {
                "message": f"Successfully ingested {len(documents)} documents",
                "document_ids": ids,
                "total_documents": len(documents)
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to ingest batch")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch ingestion failed: {str(e)}")

@router.post("/search")
async def search_contracts(
    query: str,
    limit: int = Query(5, ge=1, le=20),
    min_score: float = Query(0.0, ge=0.0, le=1.0),
    vendor: Optional[str] = None,
    contract_type: Optional[str] = None
):
    """Search contracts using semantic similarity"""
    try:
        store = await get_chroma_store()
        
        # Build metadata filter
        filter_metadata = {}
        if vendor:
            filter_metadata["vendor"] = vendor
        if contract_type:
            filter_metadata["type"] = contract_type
        
        # Search ChromaDB
        results = await store.similarity_search(
            query_text=query,
            k=limit,
            filter_metadata=filter_metadata if filter_metadata else None
        )
        
        # Filter by minimum score
        filtered_results = [
            result for result in results 
            if result.get("score", 0) >= min_score
        ]
        
        return {
            "query": query,
            "total_results": len(filtered_results),
            "max_results": limit,
            "min_score": min_score,
            "filters": filter_metadata,
            "results": filtered_results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@router.delete("/document/{document_id}")
async def delete_document(document_id: str):
    """Delete a document from ChromaDB"""
    try:
        store = await get_chroma_store()
        success = await store.delete_documents([document_id])
        
        if success:
            return {
                "message": f"Document {document_id} deleted successfully",
                "document_id": document_id
            }
        else:
            raise HTTPException(status_code=404, detail="Document not found or failed to delete")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete failed: {str(e)}")

@router.get("/search/vendors")
async def search_by_vendor(
    vendor: str,
    limit: int = Query(10, ge=1, le=50)
):
    """Get all contracts for a specific vendor"""
    try:
        store = await get_chroma_store()
        
        # Search with vendor filter
        results = await store.similarity_search(
            query_text=vendor,  # Use vendor name as query
            k=limit,
            filter_metadata={"vendor": vendor}
        )
        
        return {
            "vendor": vendor,
            "contract_count": len(results),
            "contracts": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vendor search failed: {str(e)}")

@router.get("/search/types")
async def search_by_type(
    contract_type: str,
    limit: int = Query(10, ge=1, le=50)
):
    """Get all contracts of a specific type"""
    try:
        store = await get_chroma_store()
        
        # Search with type filter
        results = await store.similarity_search(
            query_text=contract_type,
            k=limit,
            filter_metadata={"type": contract_type}
        )
        
        return {
            "contract_type": contract_type,
            "contract_count": len(results),
            "contracts": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Type search failed: {str(e)}")
