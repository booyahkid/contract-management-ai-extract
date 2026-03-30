from pdf2image import convert_from_bytes
import pytesseract
import re
from datetime import datetime
from typing import List
from ..config import settings

class PDFParser:
    async def extract_text(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF using OCR"""
        try:
            images = convert_from_bytes(pdf_bytes)
            
            full_text = ""
            for i, image in enumerate(images):
                text = pytesseract.image_to_string(image, lang=settings.tesseract_lang)
                full_text += f"\n--- Page {i+1} ---\n{text}"
            
            return full_text
        except Exception as e:
            raise Exception(f"PDF text extraction failed: {str(e)}")

def clean_date(date_str: str) -> str:
    """Clean and validate date string to YYYY-MM-DD format"""
    if not date_str or date_str.strip() == "":
        return ""
    
    date_str = date_str.strip()
    date_formats = [
        "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", 
        "%d %B %Y", "%d %b %Y", "%B %d, %Y",
        "%Y/%m/%d", "%m/%d/%Y"
    ]
    
    for fmt in date_formats:
        try:
            parsed_date = datetime.strptime(date_str, fmt)
            return parsed_date.strftime("%Y-%m-%d")
        except ValueError:
            continue
    
    return date_str

def clean_amount(amount_str) -> float:
    """Clean amount string and convert to float"""
    if not amount_str:
        return 0.0
    
    # Remove currency symbols and separators
    cleaned = re.sub(r'[Rp.,\s]', '', str(amount_str))
    
    try:
        return float(cleaned)
    except ValueError:
        return 0.0

def validate_contract_data(data: dict) -> dict:
    """Validate and clean contract data"""
    required_fields = [
        'contract_type', 'contract_number', 'contract_name'
    ]
    
    # Ensure required fields are not empty
    for field in required_fields:
        if not data.get(field) or data[field].strip() == "":
            data[field] = f"Unknown {field.replace('_', ' ').title()}"
    
    # Clean dates
    for date_field in ['contract_date', 'start_date', 'end_date']:
        if date_field in data:
            data[date_field] = clean_date(data[date_field])
    
    # Clean amounts
    for amount_field in ['ats_amount', 'jsl_amount', 'subscription_amount']:
        if amount_field in data:
            data[amount_field] = clean_amount(data[amount_field])
    
    return data
