from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from ..services.ocr import OCRService
from ..services.ollama import OllamaService
from ..services.chroma_store import ChromaVectorStore
from ..utils.parser import PDFParser, validate_contract_data
from ..utils.prompt import PromptTemplates
from ..config import settings
import tempfile
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/extract")
async def extract_from_pdf(
    file: UploadFile = File(...), 
    contract_id: Optional[int] = Query(None, description="Contract ID to associate with extracted content"),
    add_to_rag: Optional[bool] = Query(False, description="Automatically add extracted content to RAG system")
):
    """Extract contract data from PDF using smart extraction (OCR or text-based)"""
    # Validate file
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF format")
    
    if file.size and file.size > settings.max_file_size:
        raise HTTPException(status_code=400, detail=f"File too large (max {settings.max_file_size/1024/1024:.0f}MB)")
    
    temp_file_path = None
    try:
        # Read PDF bytes
        pdf_bytes = await file.read()
        
        # Save to temporary file for PDF analysis
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_file_path = temp_file.name
        
        # Use smart OCR extraction
        ocr_service = OCRService()
        extracted_text, extraction_method = await ocr_service.extract_text_from_pdf_smart(temp_file_path)
        
        logger.info(f"Used {extraction_method} for {file.filename}")
        
        # Process with LLM
        ollama_service = OllamaService()
        prompt = PromptTemplates.contract_extraction_prompt(extracted_text)
        extraction_result = await ollama_service.generate(prompt)
        
        # Validate and clean the result
        cleaned_result = validate_contract_data(extraction_result)
        
        # Optionally add to RAG system
        rag_integration = None
        if add_to_rag and contract_id:
            try:
                logger.info(f"Adding extracted content to RAG for contract {contract_id}")
                
                # Create document for RAG ingestion
                document_id = f"contract_{contract_id}_extracted_{file.filename.replace('.pdf', '')}"
                
                # Prepare metadata
                metadata = {
                    "contract_id": contract_id,
                    "document_id": document_id,
                    "document_type": "extracted_contract",
                    "source": "pdf_extraction",
                    "original_filename": file.filename,
                    "extraction_method": extraction_method,
                    "file_size": len(pdf_bytes),
                    "extraction_date": "2025-08-21T16:45:00Z",
                    "structured_data": cleaned_result,
                    "searchable_text": f"{file.filename} {cleaned_result.get('contract_name', '')} {cleaned_result.get('vendor', '')} {cleaned_result.get('contract_type', '')}"
                }
                
                # Prepare text for RAG
                rag_text = f"""Contract Extraction from {file.filename}
Contract ID: {contract_id}
Extraction Method: {extraction_method}
Extraction Date: 2025-08-21

Structured Contract Data:
{str(cleaned_result)}

Raw Extracted Text:
{extracted_text}"""
                
                # Add to ChromaDB
                chroma_store = ChromaVectorStore()
                success = await chroma_store.add_document(
                    text=rag_text,
                    metadata=metadata,
                    document_id=document_id
                )
                
                if success:
                    rag_integration = {
                        "success": True,
                        "document_id": document_id,
                        "message": "Extracted content successfully added to RAG system"
                    }
                    logger.info(f"Successfully added extraction to RAG: {document_id}")
                else:
                    rag_integration = {
                        "success": False,
                        "error": "Failed to add to RAG system"
                    }
                    
            except Exception as rag_error:
                logger.error(f"RAG integration failed: {str(rag_error)}")
                rag_integration = {
                    "success": False,
                    "error": str(rag_error)
                }
        
        response = {
            "extracted": cleaned_result,
            "fileMeta": {
                "original_name": file.filename,
                "mime_type": file.content_type,
                "size": len(pdf_bytes),
                "file_path": "",
                "extraction_method": extraction_method
            },
            "raw_text": extracted_text,
            "status": "success"
        }
        
        # Add RAG integration info if requested
        if add_to_rag:
            response["rag_integration"] = rag_integration
            
        return response
        
    except Exception as e:
        logger.error(f"Extraction failed for {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

@router.post("/analyze-pdf")
async def analyze_pdf_content(file: UploadFile = File(...)):
    """Analyze PDF to determine if OCR is needed or direct text extraction is sufficient"""
    # Validate file
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF format")
    
    if file.size and file.size > settings.max_file_size:
        raise HTTPException(status_code=400, detail=f"File too large (max {settings.max_file_size/1024/1024:.0f}MB)")
    
    temp_file_path = None
    try:
        # Read PDF bytes
        pdf_bytes = await file.read()
        
        # Save to temporary file for analysis
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_file_path = temp_file.name
        
        # Analyze PDF
        ocr_service = OCRService()
        analysis = await ocr_service.get_pdf_analysis(temp_file_path)
        
        return {
            "filename": file.filename,
            "file_size": len(pdf_bytes),
            "analysis": analysis,
            "recommendation": {
                "needs_ocr": analysis["needs_ocr"],
                "extraction_method": analysis["extraction_method"],
                "processing_time_estimate": _get_processing_time_estimate(analysis),
                "quality_score": _get_quality_score(analysis)
            },
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"PDF analysis failed for {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

def _get_processing_time_estimate(analysis: dict) -> str:
    """Estimate processing time based on analysis"""
    method = analysis.get('extraction_method', 'ocr')
    pages = analysis.get('total_pages', 1)
    
    if method == 'text':
        return f"Fast (~{pages * 0.1:.1f}s)"
    elif method == 'mixed':
        return f"Medium (~{pages * 0.5:.1f}s)"
    else:
        return f"Slow (~{pages * 2:.1f}s)"

def _get_quality_score(analysis: dict) -> float:
    """Calculate quality score based on text content ratio"""
    ratio = analysis.get('text_content_ratio', 0)
    if ratio >= 0.8:
        return 0.9
    elif ratio >= 0.5:
        return 0.7
    elif ratio >= 0.2:
        return 0.5
    else:
        return 0.3

@router.post("/test-ocr")
async def test_ocr_only(file: UploadFile = File(...)):
    """Test smart extraction functionality without LLM processing"""
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="File must be PDF format")
    
    if file.size and file.size > settings.max_file_size:
        raise HTTPException(status_code=400, detail=f"File too large (max {settings.max_file_size/1024/1024:.0f}MB)")
    
    temp_file_path = None
    try:
        # Read PDF bytes  
        pdf_bytes = await file.read()
        
        # Save to temporary file for analysis
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_file.write(pdf_bytes)
            temp_file_path = temp_file.name
        
        # Use smart extraction
        ocr_service = OCRService()
        extracted_text, extraction_method = await ocr_service.extract_text_from_pdf_smart(temp_file_path)
        
        # Get analysis for additional info
        analysis = await ocr_service.get_pdf_analysis(temp_file_path)
        
        return {
            "filename": file.filename,
            "extraction_method": extraction_method,
            "analysis": analysis,
            "pages_processed": analysis.get('total_pages', 0),
            "extracted_text": extracted_text,
            "character_count": len(extracted_text),
            "text_content_ratio": analysis.get('text_content_ratio', 0),
            "status": "success"
        }
    except Exception as e:
        logger.error(f"Smart OCR test failed for {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Smart OCR failed: {str(e)}")
    finally:
        # Clean up temporary file
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

@router.post("/validate-extraction")
async def validate_extraction_data(extraction_data: dict):
    """Validate and clean extraction data"""
    try:
        cleaned_data = validate_contract_data(extraction_data)
        return {
            "validated_data": cleaned_data,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")
