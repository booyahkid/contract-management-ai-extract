#!/usr/bin/env python3
"""
Integration test for dual vector database setup (PostgreSQL + ChromaDB)
"""
import sys
import os
import asyncio
import json

# Add app directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from services.chroma_store import ChromaVectorStore

async def test_dual_database_integration():
    """Test ChromaDB integration with contract management"""
    print("🔗 Testing Dual Vector Database Integration...")
    print("   PostgreSQL + pgvector (existing)")
    print("   ChromaDB (new local alternative)")
    
    # Initialize ChromaDB
    chroma_store = ChromaVectorStore()
    
    # Sample contract data
    contract_data = [
        {
            "text": "Software License Agreement between Company ABC and TechVendor Corp for enterprise software licensing covering 500 users with annual renewal terms. Contract value: $250,000 annually. Contract period: January 2024 to December 2024.",
            "metadata": {
                "contract_id": "CTR-2024-001",
                "vendor": "TechVendor Corp",
                "type": "Software License",
                "value": 250000,
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",
                "status": "active",
                "department": "IT"
            }
        },
        {
            "text": "Cloud Infrastructure Service Agreement with CloudProvider Inc for AWS infrastructure management and support services. Monthly cost: $15,000. Includes 24/7 monitoring and support.",
            "metadata": {
                "contract_id": "CTR-2024-002", 
                "vendor": "CloudProvider Inc",
                "type": "Service Agreement",
                "value": 180000,
                "start_date": "2024-02-01",
                "end_date": "2025-01-31",
                "status": "active",
                "department": "IT"
            }
        },
        {
            "text": "Office Equipment Lease Agreement with OfficeSupply Ltd for 50 desktop computers and monitors. Monthly lease payment: $2,500. Contract includes maintenance and warranty.",
            "metadata": {
                "contract_id": "CTR-2024-003",
                "vendor": "OfficeSupply Ltd", 
                "type": "Lease Agreement",
                "value": 30000,
                "start_date": "2024-03-01",
                "end_date": "2026-02-28",
                "status": "active",
                "department": "Operations"
            }
        }
    ]
    
    print("\n1. Ingesting Sample Contracts to ChromaDB:")
    try:
        texts = [contract["text"] for contract in contract_data]
        metadatas = [contract["metadata"] for contract in contract_data]
        ids = [contract["metadata"]["contract_id"] for contract in contract_data]
        
        success = await chroma_store.add_documents(texts, metadatas, ids)
        if success:
            print(f"   ✅ Successfully ingested {len(contract_data)} contracts")
        else:
            print("   ❌ Failed to ingest contracts")
            return
    except Exception as e:
        print(f"   ❌ Ingestion error: {e}")
        return
    
    print("\n2. Business Intelligence Queries:")
    
    # Strategic query examples
    queries = [
        "What software contracts are expiring soon?",
        "Which vendor has the highest contract value?", 
        "Show me all IT department contracts",
        "What are the monthly costs for cloud services?",
        "List all active lease agreements"
    ]
    
    for i, query in enumerate(queries):
        print(f"\n   Query {i+1}: '{query}'")
        try:
            results = await chroma_store.similarity_search(query, k=3)
            
            if results:
                print(f"   Found {len(results)} relevant contracts:")
                for j, result in enumerate(results):
                    metadata = result['metadata']
                    score = result.get('score', 0)
                    print(f"     {j+1}. {metadata['vendor']} | {metadata['type']} | Score: {score:.3f}")
                    print(f"        Value: ${metadata['value']:,} | Status: {metadata['status']}")
            else:
                print("   No results found")
                
        except Exception as e:
            print(f"   ❌ Query error: {e}")
    
    print("\n3. Metadata Filtering Examples:")
    
    # Vendor-specific search
    print("\n   A. Contracts by Vendor (TechVendor Corp):")
    try:
        results = await chroma_store.similarity_search(
            "software licensing",
            k=10,
            filter_metadata={"vendor": "TechVendor Corp"}
        )
        for result in results:
            metadata = result['metadata']
            print(f"     • {metadata['contract_id']} | {metadata['type']} | ${metadata['value']:,}")
    except Exception as e:
        print(f"     ❌ Vendor filter error: {e}")
    
    # Department-specific search  
    print("\n   B. Contracts by Department (IT):")
    try:
        results = await chroma_store.similarity_search(
            "IT services",
            k=10,
            filter_metadata={"department": "IT"}
        )
        for result in results:
            metadata = result['metadata']
            print(f"     • {metadata['vendor']} | {metadata['type']} | ${metadata['value']:,}")
    except Exception as e:
        print(f"     ❌ Department filter error: {e}")
    
    # Contract type search
    print("\n   C. Contracts by Type (Service Agreement):")
    try:
        results = await chroma_store.similarity_search(
            "service agreement",
            k=10, 
            filter_metadata={"type": "Service Agreement"}
        )
        for result in results:
            metadata = result['metadata']
            print(f"     • {metadata['vendor']} | Monthly: ${metadata['value']/12:,.0f}")
    except Exception as e:
        print(f"     ❌ Type filter error: {e}")
    
    print("\n4. Database Statistics:")
    try:
        stats = await chroma_store.get_stats()
        print(f"   Collection: {stats['collection_name']}")
        print(f"   Total Contracts: {stats['total_embeddings']}")
        print(f"   Database Path: {stats['database_path']}")
        print(f"   Status: {stats['status']}")
    except Exception as e:
        print(f"   ❌ Stats error: {e}")
    
    print("\n5. Integration Recommendations:")
    print("   📊 Use Cases for Dual Database Setup:")
    print("     • PostgreSQL: Structured queries, transactions, relationships")
    print("     • ChromaDB: Semantic search, document similarity, AI insights")
    print("   ")
    print("   🔄 Integration Patterns:")
    print("     • Sync contract metadata to both databases")
    print("     • Use PostgreSQL for operational queries")  
    print("     • Use ChromaDB for semantic search and AI analysis")
    print("     • Combine results for comprehensive contract intelligence")
    
    print("\n✅ Dual Database Integration Test Complete!")

if __name__ == "__main__":
    asyncio.run(test_dual_database_integration())
