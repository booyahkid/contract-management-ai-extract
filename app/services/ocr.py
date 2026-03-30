import pytesseract
from pdf2image import convert_from_bytes
from typing import List, Tuple
from ..config import settings
from .pdf_analyzer import pdf_analyzer
import logging

logger = logging.getLogger(__name__)

class OCRService:
    def __init__(self):
        self.lang = settings.tesseract_lang
    
    async def extract_text_from_pdf_smart(self, file_path: str) -> Tuple[str, str]:
        """
        Extract text from PDF using smart detection to determine if OCR is needed.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Tuple of (extracted_text, method_used)
        """
        try:
            # Analyze PDF to determine best extraction method
            analysis = pdf_analyzer.analyze_pdf(file_path)
            
            logger.info(f"PDF analysis for {file_path}: {analysis['extraction_method']} method recommended")
            logger.info(f"Text content ratio: {analysis['text_content_ratio']:.2f}, Pages: {analysis['total_pages']}")
            
            if analysis['extraction_method'] == 'text':
                # Use direct text extraction (fastest)
                text = pdf_analyzer._extract_text_direct(file_path)
                return text, 'text_extraction'
            
            elif analysis['extraction_method'] == 'mixed':
                # Use mixed approach - text extraction with OCR fallback
                text = await self._extract_mixed_approach(file_path, analysis)
                return text, 'mixed_extraction'
            
            else:
                # Use OCR extraction (slowest but works with image-based PDFs)
                with open(file_path, 'rb') as f:
                    pdf_bytes = f.read()
                text = await self.extract_text_from_pdf_bytes(pdf_bytes)
                return text, 'ocr_extraction'
                
        except Exception as e:
            logger.error(f"Error in smart PDF extraction: {str(e)}")
            # Fallback to OCR if analysis fails
            try:
                with open(file_path, 'rb') as f:
                    pdf_bytes = f.read()
                text = await self.extract_text_from_pdf_bytes(pdf_bytes)
                return text, 'ocr_fallback'
            except Exception as fallback_error:
                logger.error(f"OCR fallback also failed: {str(fallback_error)}")
                raise Exception(f"All text extraction methods failed: {str(e)}")
    
    async def _extract_mixed_approach(self, file_path: str, analysis: dict) -> str:
        """
        Extract text using mixed approach for PDFs with both text and images.
        """
        import fitz
        
        try:
            doc = fitz.open(file_path)
            full_text = ""
            
            for page_num in range(doc.page_count):
                page = doc[page_num]
                page_text = page.get_text()
                
                # If page has sufficient text, use direct extraction
                if len(page_text.strip()) > 100:  # text threshold
                    full_text += f"\n--- Page {page_num + 1} (Text) ---\n{page_text}"
                else:
                    # Use OCR for this page
                    try:
                        # Convert page to image and use OCR
                        pix = page.get_pixmap()
                        img_data = pix.tobytes("png")
                        
                        # Convert to PIL Image for OCR
                        from PIL import Image
                        import io
                        img = Image.open(io.BytesIO(img_data))
                        
                        ocr_text = pytesseract.image_to_string(img, lang=self.lang)
                        full_text += f"\n--- Page {page_num + 1} (OCR) ---\n{ocr_text}"
                    except Exception as page_error:
                        logger.warning(f"OCR failed for page {page_num + 1}: {str(page_error)}")
                        full_text += f"\n--- Page {page_num + 1} (OCR Failed) ---\n"
            
            doc.close()
            return full_text
            
        except Exception as e:
            logger.error(f"Mixed approach extraction failed: {str(e)}")
            raise e
    
    async def get_pdf_analysis(self, file_path: str) -> dict:
        """
        Get PDF analysis without extracting text.
        Useful for determining extraction strategy before processing.
        """
        return pdf_analyzer.analyze_pdf(file_path)
    
    async def extract_text_from_images(self, images: List) -> str:
        """Extract text from list of images using OCR"""
        full_text = ""
        for i, image in enumerate(images):
            try:
                text = pytesseract.image_to_string(image, lang=self.lang)
                full_text += f"\n--- Page {i+1} ---\n{text}"
            except Exception as e:
                full_text += f"\n--- Page {i+1} (Error: {str(e)}) ---\n"
        return full_text
    
    async def extract_text_from_pdf_bytes(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF bytes"""
        try:
            images = convert_from_bytes(pdf_bytes)
            return await self.extract_text_from_images(images)
        except Exception as e:
            raise Exception(f"PDF processing failed: {str(e)}")
    
    async def health_check(self) -> str:
        """Check OCR service health"""
        try:
            # Test with a simple image (1x1 white pixel)
            from PIL import Image
            test_image = Image.new('RGB', (1, 1), color='white')
            pytesseract.image_to_string(test_image)
            return "available"
        except Exception:
            return "unavailable"
