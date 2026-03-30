import chromadb
from chromadb.config import Settings
import os
from typing import List, Dict, Any, Optional
import uuid

# For standalone usage
try:
    from ..config import settings
except ImportError:
    # Fallback for standalone testing
    class MockSettings:
        CHROMA_DB_PATH = "./chroma_db"
        CHROMA_COLLECTION_NAME = "contracts"
    settings = MockSettings()

class ChromaVectorStore:
    """Local ChromaDB vector store for contract embeddings"""
    
    def __init__(self):
        # Create persistent local ChromaDB
        self.chroma_db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "chroma_db")
        
        # Ensure directory exists
        os.makedirs(self.chroma_db_path, exist_ok=True)
        
        # Initialize ChromaDB client with persistent storage
        self.client = chromadb.PersistentClient(
            path=self.chroma_db_path,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Create or get contract collection
        self.collection_name = "contract_embeddings"
        try:
            self.collection = self.client.get_collection(self.collection_name)
            print(f"✅ Connected to existing ChromaDB collection: {self.collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Contract document embeddings for RAG"}
            )
            print(f"✅ Created new ChromaDB collection: {self.collection_name}")
    
    async def add_embeddings(self, texts: List[str], embeddings: List[List[float]], 
                           metadatas: List[Dict[str, Any]], ids: Optional[List[str]] = None) -> bool:
        """Add embeddings to ChromaDB"""
        try:
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in texts]
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"✅ Added {len(texts)} embeddings to ChromaDB")
            return True
            
        except Exception as e:
            print(f"❌ Error adding embeddings to ChromaDB: {e}")
            return False
    
    async def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]], 
                          ids: Optional[List[str]] = None) -> bool:
        """Add documents to ChromaDB (uses ChromaDB's built-in embedding)"""
        try:
            # Generate IDs if not provided
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in texts]
            
            # Add to collection (ChromaDB will handle embedding generation)
            self.collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"✅ Added {len(texts)} documents to ChromaDB")
            return True
            
        except Exception as e:
            print(f"❌ Error adding documents to ChromaDB: {e}")
            return False
    
    async def search_similar(self, query_embedding: List[float], limit: int = 5, 
                           where: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Search for similar embeddings"""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                where=where,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        'text': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i],
                        'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                    })
            
            return formatted_results
            
        except Exception as e:
            print(f"❌ Error searching ChromaDB: {e}")
            return []
    
    async def similarity_search(self, query_text: str, k: int = 5, 
                              filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Search for similar documents using text query"""
        try:
            results = self.collection.query(
                query_texts=[query_text],
                n_results=k,
                where=filter_metadata,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            if results['documents'] and len(results['documents'][0]) > 0:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        'content': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i],
                        'distance': results['distances'][0][i],
                        'score': 1 - results['distances'][0][i]  # Convert distance to similarity
                    })
            
            return formatted_results
            
        except Exception as e:
            print(f"❌ Error searching ChromaDB: {e}")
            return []
    
    async def delete_by_contract_id(self, contract_id: int) -> bool:
        """Delete all embeddings for a specific contract"""
        try:
            # Query to find documents with specific contract_id
            results = self.collection.get(
                where={"contract_id": contract_id},
                include=["documents"]
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                print(f"✅ Deleted {len(results['ids'])} embeddings for contract {contract_id}")
                return True
            else:
                print(f"ℹ️ No embeddings found for contract {contract_id}")
                return True
                
        except Exception as e:
            print(f"❌ Error deleting from ChromaDB: {e}")
            return False
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get ChromaDB statistics"""
        try:
            count = self.collection.count()
            
            return {
                "total_embeddings": count,
                "collection_name": self.collection_name,
                "database_path": self.chroma_db_path,
                "status": "healthy"
            }
            
        except Exception as e:
            return {
                "total_embeddings": 0,
                "collection_name": self.collection_name,
                "database_path": self.chroma_db_path,
                "status": "error",
                "error": str(e)
            }
    
    async def reset_collection(self) -> bool:
        """Reset the entire collection (careful!)"""
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Contract document embeddings for RAG"}
            )
            print(f"✅ Reset ChromaDB collection: {self.collection_name}")
            return True
            
        except Exception as e:
            print(f"❌ Error resetting ChromaDB: {e}")
            return False
    
    async def add_document(self, text: str, metadata: Dict[str, Any], document_id: str = None) -> bool:
        """Add a single document to ChromaDB"""
        try:
            if not document_id:
                document_id = f"doc_{hash(text)}"
            
            # Ensure metadata contains required fields
            metadata = {
                **metadata,
                "document_id": document_id,
                "ingestion_date": metadata.get("ingestion_date", "2025-08-21T16:45:00Z")
            }
            
            self.collection.add(
                documents=[text],
                metadatas=[metadata],
                ids=[document_id]
            )
            
            print(f"✅ Document added to ChromaDB: {document_id}")
            return True
            
        except Exception as e:
            print(f"❌ Error adding document to ChromaDB: {e}")
            return False

    async def get_documents_by_metadata(self, filter_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get documents by metadata filter"""
        try:
            results = self.collection.get(
                where=filter_metadata,
                include=["documents", "metadatas", "ids"]
            )
            
            # Format results
            formatted_results = []
            if results['documents']:
                for i in range(len(results['documents'])):
                    formatted_results.append({
                        'id': results['ids'][i],
                        'content': results['documents'][i],
                        'metadata': results['metadatas'][i]
                    })
            
            return formatted_results
            
        except Exception as e:
            print(f"❌ Error getting documents by metadata: {e}")
            return []

    async def get_all_documents(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Get all documents from ChromaDB with pagination"""
        try:
            # ChromaDB doesn't support direct offset, so we get all and slice
            results = self.collection.get(
                include=["documents", "metadatas", "ids"]
            )
            
            # Format results
            formatted_results = []
            if results['documents']:
                total_docs = len(results['documents'])
                start_idx = offset
                end_idx = min(offset + limit, total_docs)
                
                for i in range(start_idx, end_idx):
                    formatted_results.append({
                        'id': results['ids'][i],
                        'content': results['documents'][i],
                        'metadata': results['metadatas'][i]
                    })
            
            return formatted_results
            
        except Exception as e:
            print(f"❌ Error getting all documents: {e}")
            return []

    async def get_document_by_id(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific document by ID"""
        try:
            results = self.collection.get(
                ids=[document_id],
                include=["documents", "metadatas"]
            )
            
            if results['documents'] and len(results['documents']) > 0:
                return {
                    'id': document_id,
                    'content': results['documents'][0],
                    'metadata': results['metadatas'][0]
                }
            
            return None
            
        except Exception as e:
            print(f"❌ Error getting document {document_id}: {e}")
            return None

    async def health_check(self) -> Dict[str, Any]:
        """Check ChromaDB health"""
        try:
            count = self.collection.count()
            return {
                "status": "healthy",
                "document_count": count,
                "database_path": self.chroma_db_path,
                "collection": self.collection_name
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "database_path": self.chroma_db_path
            }
