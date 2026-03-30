#!/usr/bin/env python3
"""
Test script to ingest contract data into ChromaDB and test RAG functionality
"""

import asyncio
import sys
import os

# Add the app directory to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from app.services.chroma_store import ChromaVectorStore
from app.services.embedder import EmbedderService

async def test_chromadb_ingestion():
    """Test ingesting contract data into ChromaDB"""
    
    # Initialize services
    chroma_store = ChromaVectorStore()
    embedder = EmbedderService()
    
    print("🔍 Testing ChromaDB ingestion...")
    
    # Sample contract data
    contract_data = {
        "contract_id": 4,
        "contract_number": "0001/AAA/SSS.DDDD.ABCD/2024",
        "contract_name": "SURAT PERJANJIAN PENGADAAN JASA SERVICE SISTEM IT KANTOR PUSAT",
        "contract_type": "Kontrak",
        "vendor": "PT TeknALOGI",
        "category": "IT Services",
        "department": "IT Department",
        "notes": "Contract created from AI extraction"
    }
    
    # Create searchable text
    contract_text = f"""
    Kontrak: {contract_data['contract_name']}
    Nomor: {contract_data['contract_number']}
    Jenis: {contract_data['contract_type']}
    Vendor: {contract_data['vendor']}
    Kategori: {contract_data['category']}
    Departemen: {contract_data['department']}
    Catatan: {contract_data['notes']}
    """
    
    try:
        # Generate embedding
        print("📊 Generating embedding...")
        embedding = await embedder.embed_text(contract_text)
        print(f"✅ Generated embedding with {len(embedding)} dimensions")
        
        # Prepare metadata
        metadata = {
            "contract_id": contract_data['contract_id'],
            "contract_number": contract_data['contract_number'],
            "contract_name": contract_data['contract_name'],
            "vendor": contract_data['vendor'],
            "contract_type": contract_data['contract_type'],
            "category": contract_data['category'],
            "section_type": "contract_summary",
            "chunk_index": 0
        }
        
        # Add to ChromaDB
        print("💾 Adding to ChromaDB...")
        success = await chroma_store.add_embeddings(
            texts=[contract_text],
            embeddings=[embedding],
            metadatas=[metadata],
            ids=[f"contract_{contract_data['contract_id']}"]
        )
        
        if success:
            print("✅ Successfully added contract to ChromaDB")
        else:
            print("❌ Failed to add contract to ChromaDB")
            return False
            
        # Test search
        print("🔍 Testing search...")
        search_text = "kontrak PT TeknALOGI sistem IT"
        search_embedding = await embedder.embed_text(search_text)
        
        results = await chroma_store.search_similar(
            query_embedding=search_embedding,
            limit=3
        )
        
        print(f"📋 Found {len(results)} results:")
        for i, result in enumerate(results):
            print(f"  {i+1}. Similarity: {result.get('similarity', 0):.3f}")
            print(f"     Text: {result.get('text', '')[:100]}...")
            print(f"     Vendor: {result.get('metadata', {}).get('vendor', 'N/A')}")
            print()
        
        # Get stats
        stats = await chroma_store.get_stats()
        print(f"📊 ChromaDB Stats: {stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting ChromaDB RAG test...")
    success = asyncio.run(test_chromadb_ingestion())
    if success:
        print("✅ RAG test completed successfully!")
    else:
        print("❌ RAG test failed!")
