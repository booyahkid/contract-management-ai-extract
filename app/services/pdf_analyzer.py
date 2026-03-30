"""
PDF Analysis Service for determining if OCR is needed or direct text extraction is sufficient.
"""
import fitz  # PyMuPDF
import logging
from typing import Dict, Any, Tuple
import os

logger = logging.getLogger(__name__)

class PDFAnalyzer:
    """Service for analyzing PDFs and determining optimal text extraction method."""
    
    def __init__(self):
        """Initialize PDF analyzer."""
        self.text_threshold = 100  # Minimum characters to consider as text-based
        
    def analyze_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Analyze PDF to determine if OCR is needed or direct text extraction is sufficient.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Dict containing analysis results:
            - needs_ocr: boolean indicating if OCR is required
            - text_content_ratio: ratio of extractable text (0.0 to 1.0)
            - total_pages: number of pages in PDF
            - has_extractable_text: boolean if any text is directly extractable
            - extraction_method: recommended method ('text', 'ocr', 'mixed')
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"PDF file not found: {file_path}")
                
            doc = fitz.open(file_path)
            total_pages = len(doc)
            pages_with_text = 0
            total_text_length = 0
            
            # Analyze each page
            for page_num in range(total_pages):
                page = doc[page_num]
                text = page.get_text()
                
                # Check if page has meaningful text content
                if len(text.strip()) > self.text_threshold:
                    pages_with_text += 1
                    total_text_length += len(text)
            
            doc.close()
            
            # Calculate text content ratio
            text_content_ratio = pages_with_text / total_pages if total_pages > 0 else 0
            has_extractable_text = pages_with_text > 0
            
            # Determine extraction method
            if text_content_ratio >= 0.8:
                extraction_method = 'text'
                needs_ocr = False
            elif text_content_ratio >= 0.3:
                extraction_method = 'mixed'
                needs_ocr = True
            else:
                extraction_method = 'ocr'
                needs_ocr = True
            
            logger.info(f"PDF analysis for {file_path}: {extraction_method} method recommended")
            
            return {
                'needs_ocr': needs_ocr,
                'text_content_ratio': text_content_ratio,
                'total_pages': total_pages,
                'pages_with_text': pages_with_text,
                'has_extractable_text': has_extractable_text,
                'extraction_method': extraction_method,
                'total_text_length': total_text_length
            }
            
        except Exception as e:
            logger.error(f"Error analyzing PDF {file_path}: {str(e)}")
            # Default to OCR if analysis fails
            return {
                'needs_ocr': True,
                'text_content_ratio': 0.0,
                'total_pages': 0,
                'pages_with_text': 0,
                'has_extractable_text': False,
                'extraction_method': 'ocr',
                'total_text_length': 0,
                'error': str(e)
            }
    
    def extract_text_smart(self, file_path: str) -> Tuple[str, str]:
        """
        Extract text using the most appropriate method based on PDF analysis.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Tuple of (extracted_text, method_used)
        """
        analysis = self.analyze_pdf(file_path)
        
        if analysis['extraction_method'] == 'text':
            # Use direct text extraction
            return self._extract_text_direct(file_path), 'text'
        elif analysis['extraction_method'] == 'mixed':
            # Try text extraction first, fallback to OCR for pages without text
            return self._extract_text_mixed(file_path), 'mixed'
        else:
            # Use OCR extraction
            return self._extract_text_ocr(file_path), 'ocr'
    
    def _extract_text_direct(self, file_path: str) -> str:
        """Extract text directly from PDF."""
        try:
            doc = fitz.open(file_path)
            text = ""
            for page_num in range(len(doc)):
                page = doc[page_num]
                text += page.get_text() + "\n"
            doc.close()
            return text
        except Exception as e:
            logger.error(f"Error in direct text extraction: {str(e)}")
            return ""
    
    def _extract_text_mixed(self, file_path: str) -> str:
        """Extract text using mixed approach - direct extraction with OCR fallback."""
        try:
            doc = fitz.open(file_path)
            text = ""
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text()
                
                # If page has sufficient text, use direct extraction
                if len(page_text.strip()) > self.text_threshold:
                    text += page_text + "\n"
                else:
                    # Use OCR for this page
                    text += self._extract_page_ocr(page_num, file_path) + "\n"
            
            doc.close()
            return text
        except Exception as e:
            logger.error(f"Error in mixed text extraction: {str(e)}")
            return ""
    
    def _extract_text_ocr(self, file_path: str) -> str:
        """Extract text using OCR (fallback to existing OCR service)."""
        # This would integrate with your existing OCR service
        # For now, return a placeholder that indicates OCR should be used
        logger.info(f"OCR extraction recommended for {file_path}")
        return "[OCR_REQUIRED]"  # Placeholder for OCR integration
    
    def _extract_page_ocr(self, page_num: int, file_path: str) -> str:
        """Extract text from specific page using OCR."""
        # This would integrate with your existing OCR service for specific pages
        logger.info(f"OCR extraction for page {page_num} of {file_path}")
        return f"[OCR_REQUIRED_PAGE_{page_num}]"  # Placeholder for page-specific OCR

# Initialize global analyzer instance
pdf_analyzer = PDFAnalyzer()
