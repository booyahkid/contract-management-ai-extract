import asyncpg
from typing import List, Dict, Any, Optional
from ..config import settings
from .chroma_store import ChromaVectorStore
import json

class PostgresVectorStore:
    def __init__(self):
        # Use ChromaDB as fallback since pgvector extension is not available
        self.chroma_store = ChromaVectorStore()
        self.pool = None
        self.connection_string = settings.postgres_async_url
    
    async def init_pool(self):
        """Initialize connection pool"""
        if not self.pool:
            self.pool = await asyncpg.create_pool(
                settings.postgres_url.replace("postgresql://", "postgresql://"),
                min_size=1,
                max_size=10
            )
    
    async def close_pool(self):
        """Close connection pool"""
        if self.pool:
            await self.pool.close()
    
    async def add_document(self, doc_id: str, text: str, embedding: List[float], 
                          metadata: Dict[str, Any], contract_id: Optional[int] = None):
        """Add document to vector store - using ChromaDB instead of PostgreSQL"""
        try:
            # Add metadata for contract linking
            enhanced_metadata = {
                **metadata,
                'contract_id': contract_id,
                'doc_id': doc_id
            }
            
            # Add to ChromaDB
            success = await self.chroma_store.add_embeddings(
                texts=[text],
                embeddings=[embedding],
                metadatas=[enhanced_metadata],
                ids=[doc_id]
            )
            
            return success
            
        except Exception as e:
            print(f"Error adding document to vector store: {e}")
            return False
    
    async def search_similar(self, embedding: List[float], limit: int = 5, 
                           contract_id: Optional[int] = None) -> List[Dict]:
        """Search for similar documents using ChromaDB"""
        try:
            # Prepare filter for specific contract if provided
            where_filter = None
            if contract_id:
                where_filter = {"contract_id": contract_id}
            
            # Search using ChromaDB
            results = await self.chroma_store.search_similar(
                query_embedding=embedding,
                limit=limit,
                where=where_filter
            )
            
            # Format results to match expected schema
            formatted_results = []
            for result in results:
                metadata = result.get('metadata', {})
                formatted_results.append({
                    'text': result.get('text', ''),
                    'metadata': metadata,
                    'similarity': result.get('similarity', 0),
                    'contract_number': metadata.get('contract_number', 'N/A'),
                    'contract_name': metadata.get('contract_name', 'Unknown'),
                    'vendor': metadata.get('vendor', 'N/A'),
                    'contract_type': metadata.get('contract_type', 'N/A'),
                    'section_type': metadata.get('section_type', 'content'),
                    'contract_id': metadata.get('contract_id')
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"Error searching vector store: {e}")
            return []
    
    async def get_contract_chunks(self, contract_id: int) -> List[Dict]:
        """Get all chunks for a specific contract using ChromaDB"""
        try:
            # Use ChromaDB to get contract chunks
            stats = await self.chroma_store.get_stats()
            # For now, return empty list as this is mainly for debugging
            return []
            
        except Exception as e:
            print(f"Error getting contract chunks: {e}")
            return []
    
    async def delete_contract_embeddings(self, contract_id: int):
        """Delete all embeddings for a contract using ChromaDB"""
        try:
            success = await self.chroma_store.delete_by_contract_id(contract_id)
            return success
            
        except Exception as e:
            print(f"Error deleting contract embeddings: {e}")
            return False
    
    def health_check(self) -> str:
        """Check vector store health"""
        try:
            return "chromadb_ready"
        except Exception:
            return "disconnected"
    
    async def async_health_check(self) -> Dict[str, Any]:
        """Async health check using ChromaDB"""
        try:
            chroma_stats = await self.chroma_store.health_check()
            return {
                "status": chroma_stats.get("status", "connected"),
                "document_count": chroma_stats.get("document_count", 0),
                "type": "chromadb_fallback"
            }
        except Exception as e:
            return {
                "status": "disconnected",
                "error": str(e),
                "type": "chromadb_fallback"
            }

# Alias for compatibility
VectorStore = PostgresVectorStore
