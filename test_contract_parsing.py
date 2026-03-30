#!/usr/bin/env python3

import sys
import os
sys.path.append('/Users/bas/Developer/IGW/AI')

from app.services.contract_query import ContractQueryService

def test_contract_parsing():
    """Test contract number parsing with the problematic case"""
    
    service = ContractQueryService()
    
    test_cases = [
        "kontrak 0001/AAA/SSS.DDDD.ABCD/2024",
        "contract abcd/2024", 
        "nomor kontrak CN-2024-001",
        "kontrak PT TeknALOGI"
    ]
    
    print("Testing contract number extraction:")
    print("=" * 50)
    
    for test_case in test_cases:
        extracted = service.extract_contract_number(test_case)
        print(f"Input: {test_case}")
        print(f"Extracted: {extracted}")
        print("-" * 30)

if __name__ == "__main__":
    test_contract_parsing()
