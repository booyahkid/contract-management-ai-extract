#!/usr/bin/env python3
"""
Enhanced ChromaDB API endpoints for complete CRUD synchronization with Contract Management
"""
from fastapi import APIRouter, HTTPException, Query, Body
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from ..services.chroma_store import ChromaVectorStore
from ..services.embedder import EmbedderService
import uuid
import json
from datetime import datetime

router = APIRouter(prefix="/chroma", tags=["ChromaDB CRUD"])

# Request models for full CRUD operations
class ContractDocument(BaseModel):
    contract_id: int
    contract_number: str
    contract_name: str
    contract_type: str
    vendor: Optional[str] = None
    category: Optional[str] = None
    sub_category: Optional[str] = None
    item: Optional[str] = None
    department: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    contract_date: Optional[str] = None
    ats_amount: Optional[float] = 0
    jsl_amount: Optional[float] = 0
    subscription_amount: Optional[float] = 0
    pic_user_name: Optional[str] = None
    pic_ipm_name: Optional[str] = None
    notes: Optional[str] = None

class ContractIngestRequest(BaseModel):
    text: str
    metadata: Dict[str, Any]
    document_id: Optional[str] = None

class ContractUpdateRequest(BaseModel):
    contract_id: int
    text: str
    metadata: Dict[str, Any]

class BulkSyncRequest(BaseModel):
    contracts: List[ContractDocument]
    force_update: bool = False

# Global instances
chroma_store = None
embedder = None

async def get_chroma_store():
    """Get or create ChromaVectorStore instance"""
    global chroma_store
    if chroma_store is None:
        chroma_store = ChromaVectorStore()
    return chroma_store

async def get_embedder():
    """Get or create EmbedderService instance"""
    global embedder
    if embedder is None:
        embedder = EmbedderService()
    return embedder

def format_contract_text(contract: ContractDocument) -> str:
    """Format contract data as searchable text"""
    total_value = (contract.ats_amount or 0) + (contract.jsl_amount or 0) + (contract.subscription_amount or 0)
    
    return f"""Contract: {contract.contract_name}

Contract Number: {contract.contract_number}
Contract Type: {contract.contract_type}
Vendor: {contract.vendor or 'N/A'}
Category: {contract.category or 'N/A'}
Sub Category: {contract.sub_category or 'N/A'}
Item: {contract.item or 'N/A'}
Department: {contract.department or 'N/A'}

Contract Details:
- Start Date: {contract.start_date or 'N/A'}
- End Date: {contract.end_date or 'N/A'}
- Contract Date: {contract.contract_date or 'N/A'}
- ATS Amount: Rp {contract.ats_amount or 0:,.0f}
- JSL Amount: Rp {contract.jsl_amount or 0:,.0f}
- Subscription Amount: Rp {contract.subscription_amount or 0:,.0f}
- Total Value: Rp {total_value:,.0f}

Person in Charge:
- User: {contract.pic_user_name or 'N/A'}
- IPM: {contract.pic_ipm_name or 'N/A'}

Notes: {contract.notes or 'No additional notes'}"""

def format_contract_metadata(contract: ContractDocument) -> Dict[str, Any]:
    """Format contract metadata for ChromaDB"""
    total_value = (contract.ats_amount or 0) + (contract.jsl_amount or 0) + (contract.subscription_amount or 0)
    
    return {
        "contract_id": contract.contract_id,
        "contract_number": contract.contract_number,
        "contract_name": contract.contract_name,
        "contract_type": contract.contract_type,
        "vendor": contract.vendor,
        "category": contract.category,
        "sub_category": contract.sub_category,
        "item": contract.item,
        "department": contract.department,
        "start_date": contract.start_date,
        "end_date": contract.end_date,
        "contract_date": contract.contract_date,
        "ats_amount": contract.ats_amount,
        "jsl_amount": contract.jsl_amount,
        "subscription_amount": contract.subscription_amount,
        "total_value": total_value,
        "pic_user_name": contract.pic_user_name,
        "pic_ipm_name": contract.pic_ipm_name,
        "notes": contract.notes,
        "source": "contract_management",
        "document_type": "contract",
        "sync_timestamp": datetime.now().isoformat(),
        "searchable_text": f"{contract.contract_name} {contract.contract_number} {contract.vendor or ''} {contract.category or ''} {contract.department or ''}"
    }

# ========================================
# CRUD Operations for Contract-RAG Sync
# ========================================

@router.post("/contracts")
async def create_contract_document(contract: ContractDocument):
    """CREATE: Add new contract to RAG system"""
    try:
        store = await get_chroma_store()
        embedder_service = await get_embedder()
        
        # Format contract data
        contract_text = format_contract_text(contract)
        metadata = format_contract_metadata(contract)
        
        # Generate embedding
        embedding = await embedder_service.embed_text(contract_text)
        
        # Create document ID
        document_id = f"contract_{contract.contract_id}_{uuid.uuid4().hex[:8]}"
        
        # Add to ChromaDB
        success = await store.add_embeddings(
            texts=[contract_text],
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[document_id]
        )
        
        if success:
            return {
                "success": True,
                "operation": "CREATE",
                "contract_id": contract.contract_id,
                "contract_number": contract.contract_number,
                "document_id": document_id,
                "message": "Contract successfully added to RAG system",
                "metadata": metadata,
                "text_length": len(contract_text),
                "embedding_dimensions": len(embedding)
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to add contract to RAG system")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Create operation failed: {str(e)}")

@router.get("/contracts/{contract_id}")
async def get_contract_document(contract_id: int):
    """READ: Get contract document from RAG system"""
    try:
        store = await get_chroma_store()
        
        # Search by contract_id in metadata
        results = await store.get_documents_by_metadata({"contract_id": contract_id})
        
        if not results:
            raise HTTPException(status_code=404, detail=f"Contract {contract_id} not found in RAG system")
        
        return {
            "success": True,
            "operation": "READ",
            "contract_id": contract_id,
            "documents_found": len(results),
            "documents": results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Read operation failed: {str(e)}")

@router.put("/contracts/{contract_id}")
async def update_contract_document(contract_id: int, contract: ContractDocument):
    """UPDATE: Update contract in RAG system"""
    try:
        store = await get_chroma_store()
        embedder_service = await get_embedder()
        
        # First, delete existing documents for this contract
        delete_success = await store.delete_by_contract_id(contract_id)
        
        # Format updated contract data
        contract_text = format_contract_text(contract)
        metadata = format_contract_metadata(contract)
        metadata["operation"] = "UPDATE"
        
        # Generate new embedding
        embedding = await embedder_service.embed_text(contract_text)
        
        # Create new document ID
        document_id = f"contract_{contract.contract_id}_{uuid.uuid4().hex[:8]}"
        
        # Add updated document
        success = await store.add_embeddings(
            texts=[contract_text],
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[document_id]
        )
        
        if success:
            return {
                "success": True,
                "operation": "UPDATE",
                "contract_id": contract_id,
                "contract_number": contract.contract_number,
                "document_id": document_id,
                "message": "Contract successfully updated in RAG system",
                "deleted_previous": delete_success,
                "metadata": metadata,
                "text_length": len(contract_text)
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to update contract in RAG system")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Update operation failed: {str(e)}")

@router.delete("/contracts/{contract_id}")
async def delete_contract_document(contract_id: int):
    """DELETE: Remove contract from RAG system"""
    try:
        store = await get_chroma_store()
        
        # Get contract info before deletion
        existing_docs = await store.get_documents_by_metadata({"contract_id": contract_id})
        
        if not existing_docs:
            raise HTTPException(status_code=404, detail=f"Contract {contract_id} not found in RAG system")
        
        # Delete all documents for this contract
        success = await store.delete_by_contract_id(contract_id)
        
        if success:
            return {
                "success": True,
                "operation": "DELETE",
                "contract_id": contract_id,
                "message": f"Contract {contract_id} successfully removed from RAG system",
                "documents_deleted": len(existing_docs),
                "deleted_documents": [doc.get("id") for doc in existing_docs]
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to delete contract from RAG system")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Delete operation failed: {str(e)}")

# ========================================
# Bulk Operations for Full Synchronization
# ========================================

@router.post("/contracts/bulk-sync")
async def bulk_sync_contracts(request: BulkSyncRequest):
    """BULK SYNC: Synchronize all contracts between Management and RAG systems"""
    try:
        store = await get_chroma_store()
        embedder_service = await get_embedder()
        
        results = {
            "total_contracts": len(request.contracts),
            "successful": 0,
            "failed": 0,
            "skipped": 0,
            "details": [],
            "operation": "BULK_SYNC",
            "force_update": request.force_update
        }
        
        for contract in request.contracts:
            try:
                # Check if contract exists in RAG
                existing_docs = await store.get_documents_by_metadata({"contract_id": contract.contract_id})
                
                if existing_docs and not request.force_update:
                    results["skipped"] += 1
                    results["details"].append({
                        "contract_id": contract.contract_id,
                        "contract_number": contract.contract_number,
                        "status": "skipped",
                        "reason": "Already exists (use force_update=true to override)"
                    })
                    continue
                
                # Delete existing if force update
                if existing_docs and request.force_update:
                    await store.delete_by_contract_id(contract.contract_id)
                
                # Format and add contract
                contract_text = format_contract_text(contract)
                metadata = format_contract_metadata(contract)
                metadata["sync_operation"] = "bulk_sync"
                
                embedding = await embedder_service.embed_text(contract_text)
                document_id = f"contract_{contract.contract_id}_{uuid.uuid4().hex[:8]}"
                
                success = await store.add_embeddings(
                    texts=[contract_text],
                    embeddings=[embedding],
                    metadatas=[metadata],
                    ids=[document_id]
                )
                
                if success:
                    results["successful"] += 1
                    results["details"].append({
                        "contract_id": contract.contract_id,
                        "contract_number": contract.contract_number,
                        "document_id": document_id,
                        "status": "synced",
                        "operation": "updated" if existing_docs else "created"
                    })
                else:
                    results["failed"] += 1
                    results["details"].append({
                        "contract_id": contract.contract_id,
                        "contract_number": contract.contract_number,
                        "status": "failed",
                        "reason": "ChromaDB insertion failed"
                    })
                
                # Small delay to prevent overwhelming the system
                import asyncio
                await asyncio.sleep(0.05)
                
            except Exception as e:
                results["failed"] += 1
                results["details"].append({
                    "contract_id": contract.contract_id,
                    "contract_number": getattr(contract, 'contract_number', 'unknown'),
                    "status": "failed",
                    "error": str(e)
                })
        
        # Get final stats
        final_stats = await store.get_stats()
        results["final_document_count"] = final_stats.get("total_embeddings", 0)
        
        return results
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bulk sync failed: {str(e)}")

@router.get("/contracts")
async def list_all_contracts(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    vendor: Optional[str] = None,
    category: Optional[str] = None
):
    """LIST: Get all contracts in RAG system with filtering"""
    try:
        store = await get_chroma_store()
        
        # Build filters
        filters = {}
        if vendor:
            filters["vendor"] = vendor
        if category:
            filters["category"] = category
        
        # Get documents
        if filters:
            results = await store.get_documents_by_metadata(filters)
        else:
            results = await store.get_all_documents()
        
        # Apply pagination
        total_count = len(results)
        paginated_results = results[offset:offset + limit]
        
        return {
            "success": True,
            "operation": "LIST",
            "total_contracts": total_count,
            "returned_count": len(paginated_results),
            "offset": offset,
            "limit": limit,
            "filters": filters,
            "contracts": paginated_results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"List operation failed: {str(e)}")

# ========================================
# Synchronization Status and Health
# ========================================

@router.get("/sync/status")
async def get_sync_status():
    """Get synchronization status between Contract Management and RAG systems"""
    try:
        store = await get_chroma_store()
        stats = await store.get_stats()
        
        # Get document distribution by metadata
        all_docs = await store.get_all_documents()
        
        by_vendor = {}
        by_category = {}
        by_department = {}
        total_value = 0
        
        for doc in all_docs:
            metadata = doc.get("metadata", {})
            
            # Group by vendor
            vendor = metadata.get("vendor", "Unknown")
            by_vendor[vendor] = by_vendor.get(vendor, 0) + 1
            
            # Group by category
            category = metadata.get("category", "Unknown")
            by_category[category] = by_category.get(category, 0) + 1
            
            # Group by department
            department = metadata.get("department", "Unknown")
            by_department[department] = by_department.get(department, 0) + 1
            
            # Sum total value
            total_value += metadata.get("total_value", 0)
        
        return {
            "sync_status": "healthy",
            "last_sync": stats.get("last_modified", "unknown"),
            "rag_system": {
                "total_contracts": len(all_docs),
                "total_value": total_value,
                "database_path": stats.get("database_path"),
                "collection_name": stats.get("collection_name")
            },
            "distribution": {
                "by_vendor": dict(sorted(by_vendor.items(), key=lambda x: x[1], reverse=True)[:10]),
                "by_category": dict(sorted(by_category.items(), key=lambda x: x[1], reverse=True)),
                "by_department": dict(sorted(by_department.items(), key=lambda x: x[1], reverse=True))
            },
            "recommendations": [
                "Run bulk sync daily to ensure consistency",
                "Monitor for failed sync operations",
                "Verify contract counts match between systems"
            ]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sync status check failed: {str(e)}")

@router.post("/sync/verify")
async def verify_sync_integrity():
    """Verify data integrity between systems"""
    try:
        store = await get_chroma_store()
        all_docs = await store.get_all_documents()
        
        integrity_report = {
            "total_documents": len(all_docs),
            "missing_metadata": 0,
            "invalid_contracts": 0,
            "duplicate_contracts": {},
            "missing_required_fields": [],
            "status": "healthy"
        }
        
        contract_ids = []
        required_fields = ["contract_id", "contract_number", "contract_name"]
        
        for doc in all_docs:
            metadata = doc.get("metadata", {})
            
            # Check required fields
            for field in required_fields:
                if not metadata.get(field):
                    integrity_report["missing_required_fields"].append({
                        "document_id": doc.get("id"),
                        "missing_field": field
                    })
            
            # Check for duplicates
            contract_id = metadata.get("contract_id")
            if contract_id:
                contract_ids.append(contract_id)
                if contract_ids.count(contract_id) > 1:
                    if contract_id not in integrity_report["duplicate_contracts"]:
                        integrity_report["duplicate_contracts"][contract_id] = 0
                    integrity_report["duplicate_contracts"][contract_id] += 1
        
        # Set status based on issues found
        if (integrity_report["missing_required_fields"] or 
            integrity_report["duplicate_contracts"]):
            integrity_report["status"] = "issues_found"
        
        return integrity_report
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Integrity verification failed: {str(e)}")

# Legacy endpoint for backward compatibility
@router.post("/ingest-chroma")
async def ingest_contract_legacy(request: ContractIngestRequest):
    """Legacy endpoint for Backend integration (maintained for compatibility)"""
    try:
        store = await get_chroma_store()
        embedder_service = await get_embedder()
        
        # Generate document ID based on contract metadata
        contract_number = request.metadata.get("contract_number", "unknown")
        document_id = request.document_id or f"contract_{contract_number}_{uuid.uuid4().hex[:8]}"
        
        # Generate embedding for the text
        embedding = await embedder_service.embed_text(request.text)
        
        # Add document to ChromaDB
        success = await store.add_embeddings(
            texts=[request.text],
            embeddings=[embedding],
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
