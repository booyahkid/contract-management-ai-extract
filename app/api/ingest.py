from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel
from typing import Dict, Any, Optional
from ..services.vector_store import VectorStore
from ..services.embedder import EmbedderService
from ..utils.chunker import TextChunker
from ..utils.parser import PDFParser

router = APIRouter()

class ContractIngestRequest(BaseModel):
    contract_id: int
    contract_number: str
    contract_name: str
    contract_type: str
    vendor: str
    category: str
    department: str
    notes: str

@router.post("/ingest")
async def ingest_document(file: UploadFile = File(...), contract_id: Optional[int] = None):
    """Ingest document into vector database for RAG"""
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF format")
    
    try:
        # Extract text from PDF
        pdf_parser = PDFParser()
        pdf_bytes = await file.read()
        full_text = await pdf_parser.extract_text(pdf_bytes)
        
        # Chunk the text
        chunker = TextChunker()
        chunks = chunker.chunk_text(full_text, source=file.filename)
        
        # Generate embeddings and store
        embedder = EmbedderService()
        vector_store = VectorStore()
        
        document_id = file.filename.replace('.pdf', '')
        
        for chunk in chunks:
            embedding = await embedder.embed_text(chunk.text)
            
            await vector_store.add_document(
                doc_id=f"{document_id}_{chunk.chunk_index}",
                text=chunk.text,
                embedding=embedding,
                metadata={
                    "source": file.filename,
                    "chunk_index": chunk.chunk_index,
                    "section_type": chunk.section_type,
                    "document_type": "pdf_upload"
                },
                contract_id=contract_id
            )
        
        return {
            "message": f"Document {file.filename} ingested successfully",
            "chunks_created": len(chunks),
            "document_id": document_id,
            "contract_id": contract_id
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@router.post("/ingest-contract")
async def ingest_contract_data(request: ContractIngestRequest):
    """Ingest structured contract data for RAG"""
    try:
        # Convert contract data to searchable text
        contract_text = f"""
        Kontrak: {request.contract_name}
        Nomor: {request.contract_number}
        Jenis: {request.contract_type}
        Vendor: {request.vendor}
        Kategori: {request.category}
        Departemen: {request.department}
        Catatan: {request.notes}
        """
        
        # Chunk the contract text
        chunker = TextChunker(max_chunk_size=300)
        chunks = chunker.chunk_text(contract_text, source=f"contract_{request.contract_number}")
        
        # Generate embeddings and store
        embedder = EmbedderService()
        vector_store = VectorStore()
        
        for chunk in chunks:
            embedding = await embedder.embed_text(chunk.text)
            
            await vector_store.add_document(
                doc_id=f"contract_{request.contract_number}_{chunk.chunk_index}",
                text=chunk.text,
                embedding=embedding,
                metadata={
                    "type": "structured_contract",
                    "contract_number": request.contract_number,
                    "section_type": chunk.section_type,
                    "chunk_index": chunk.chunk_index
                },
                contract_id=request.contract_id
            )
        
        return {
            "message": "Contract data ingested successfully",
            "contract_number": request.contract_number,
            "contract_id": request.contract_id,
            "chunks_created": len(chunks)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Contract ingestion failed: {str(e)}")

@router.post("/ingest-batch")
async def ingest_batch_contracts(contracts: list[ContractIngestRequest]):
    """Ingest multiple contracts in batch"""
    results = []
    errors = []
    
    embedder = EmbedderService()
    vector_store = VectorStore()
    chunker = TextChunker(max_chunk_size=300)
    
    for contract in contracts:
        try:
            # Convert contract data to searchable text
            contract_text = f"""
            Kontrak: {contract.contract_name}
            Nomor: {contract.contract_number}
            Jenis: {contract.contract_type}
            Vendor: {contract.vendor}
            Kategori: {contract.category}
            Departemen: {contract.department}
            Catatan: {contract.notes}
            """
            
            # Chunk and embed
            chunks = chunker.chunk_text(contract_text, source=f"contract_{contract.contract_number}")
            
            for chunk in chunks:
                embedding = await embedder.embed_text(chunk.text)
                
                await vector_store.add_document(
                    doc_id=f"contract_{contract.contract_number}_{chunk.chunk_index}",
                    text=chunk.text,
                    embedding=embedding,
                    metadata={
                        "type": "structured_contract",
                        "contract_number": contract.contract_number,
                        "section_type": chunk.section_type,
                        "chunk_index": chunk.chunk_index
                    },
                    contract_id=contract.contract_id
                )
            
            results.append({
                "contract_number": contract.contract_number,
                "status": "success",
                "chunks_created": len(chunks)
            })
            
        except Exception as e:
            errors.append({
                "contract_number": contract.contract_number,
                "error": str(e)
            })
    
    return {
        "message": f"Batch ingestion completed: {len(results)} successful, {len(errors)} failed",
        "successful": results,
        "errors": errors
    }

@router.delete("/remove-contract/{contract_id}")
async def remove_contract_embeddings(contract_id: int):
    """Remove all embeddings for a specific contract"""
    try:
        vector_store = VectorStore()
        await vector_store.delete_contract_embeddings(contract_id)
        
        return {
            "message": f"Embeddings for contract ID {contract_id} removed successfully",
            "contract_id": contract_id
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Removal failed: {str(e)}")

@router.get("/stats")
async def get_ingestion_stats():
    """Get statistics about ingested documents"""
    try:
        vector_store = VectorStore()
        stats = await vector_store.async_health_check()
        
        return {
            "total_embeddings": stats.get("document_count", 0),
            "database_status": stats.get("status", "unknown"),
            "database_type": stats.get("type", "postgresql")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stats retrieval failed: {str(e)}")
