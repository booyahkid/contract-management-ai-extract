from typing import List, NamedTuple
import re

class TextChunk(NamedTuple):
    text: str
    section_type: str
    chunk_index: int

class TextChunker:
    def __init__(self, max_chunk_size: int = 500, overlap: int = 50):
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str, source: str = "") -> List[TextChunk]:
        """Split text into meaningful chunks with overlap"""
        # Clean the text first
        text = self._clean_text(text)
        
        # Split by sentences
        sentences = self._split_into_sentences(text)
        
        chunks = []
        current_chunk = ""
        current_type = "content"
        chunk_index = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Detect section type
            section_type = self._detect_section_type(sentence)
            if section_type != "content":
                current_type = section_type
            
            # Check if adding this sentence exceeds chunk size
            potential_chunk = current_chunk + (" " if current_chunk else "") + sentence
            
            if len(potential_chunk) > self.max_chunk_size and current_chunk:
                # Save current chunk
                chunks.append(TextChunk(
                    text=current_chunk.strip(),
                    section_type=current_type,
                    chunk_index=chunk_index
                ))
                chunk_index += 1
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk)
                current_chunk = overlap_text + (" " if overlap_text else "") + sentence
            else:
                current_chunk = potential_chunk
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append(TextChunk(
                text=current_chunk.strip(),
                section_type=current_type,
                chunk_index=chunk_index
            ))
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove page headers/footers
        text = re.sub(r'--- Page \d+ ---', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n', '\n', text)
        
        return text.strip()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        
        # Clean and filter
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _detect_section_type(self, sentence: str) -> str:
        """Detect the type of section based on content"""
        sentence_lower = sentence.lower()
        
        # Contract header information
        if any(keyword in sentence_lower for keyword in [
            'contract number', 'kontrak nomor', 'purchase order', 'po number'
        ]):
            return "header"
        
        # Terms and conditions
        if any(keyword in sentence_lower for keyword in [
            'whereas', 'terms and conditions', 'syarat dan ketentuan', 'pasal'
        ]):
            return "terms"
        
        # Payment information
        if any(keyword in sentence_lower for keyword in [
            'payment', 'pembayaran', 'invoice', 'amount', 'jumlah', 'harga'
        ]):
            return "payment"
        
        # Vendor/supplier information
        if any(keyword in sentence_lower for keyword in [
            'vendor', 'supplier', 'contractor', 'pemasok', 'kontraktor'
        ]):
            return "vendor_info"
        
        # Duration/timeline
        if any(keyword in sentence_lower for keyword in [
            'duration', 'period', 'timeline', 'durasi', 'periode', 'jangka waktu'
        ]):
            return "duration"
        
        # Scope of work
        if any(keyword in sentence_lower for keyword in [
            'scope', 'work', 'service', 'lingkup', 'pekerjaan', 'layanan'
        ]):
            return "scope"
        
        return "content"
    
    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from the end of current chunk"""
        if len(text) <= self.overlap:
            return text
        
        # Try to get overlap at word boundary
        words = text.split()
        overlap_words = []
        current_length = 0
        
        for word in reversed(words):
            if current_length + len(word) + 1 <= self.overlap:
                overlap_words.insert(0, word)
                current_length += len(word) + 1
            else:
                break
        
        return " ".join(overlap_words)
