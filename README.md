# AI Contract Extraction Service

A FastAPI-based service for extracting structured data from contract PDF documents using OCR and Large Language Models.

## Features

- 📄 **PDF Processing** - Convert PDF documents to images
- 🔍 **OCR Extraction** - Extract text using Tesseract with Indonesian & English support
- 🤖 **AI Processing** - Use Mistral LLM via Ollama for intelligent data extraction
- 🔍 **Health Monitoring** - Built-in health checks and dependency validation
- 📚 **Interactive Docs** - Automatic API documentation with Swagger UI
- ⚡ **Fast & Async** - Built with FastAPI for high performance

## Quick Start

### 1. Setup Environment

```bash
# Install system dependencies (macOS)
brew install tesseract tesseract-lang poppler

# Setup Python environment
./setup.sh
```

### 2. Start Ollama & Download Model

```bash
# Start Ollama (in separate terminal)
ollama serve

# Download Mistral model
ollama pull mistral
```

### 3. Run FastAPI Service

```bash
# Start the service
./run.sh
```

The service will be available at:
- **API**: http://127.0.0.1:8001
- **Interactive Docs**: http://127.0.0.1:8001/docs
- **Health Check**: http://127.0.0.1:8001/health
   brew install tesseract
   
   # Ubuntu/Debian
   sudo apt install tesseract-ocr tesseract-ocr-ind
   
   # Windows
   # Download from: https://github.com/UB-Mannheim/tesseract/wiki
   ```

3. **Poppler (for PDF processing)**
   ```bash
   # macOS
   brew install poppler
   
   # Ubuntu/Debian
   sudo apt install poppler-utils
   
   # Windows
   # Download from: https://github.com/oschwartz10612/poppler-windows
   ```

4. **Ollama with Mistral model**
   ```bash
   # Install Ollama
   curl -fsSL https://ollama.com/install.sh | sh
   
   # Pull Mistral model
   ollama pull mistral
   ```

## Quick Start

1. **Run the setup script (first time only)**
   ```bash
   cd /Users/bas/Developer/IGW/AI
   ./setup.sh
   ```

2. **Start Ollama (in separate terminal)**
   ```bash
   ollama serve
   ```

3. **Start the AI service**
   ```bash
   ./run.sh
   ```

The service will be available at http://127.0.0.1:8001

## Installation

1. **Clone and setup virtual environment**
   ```bash
   cd /Users/bas/Developer/IGW/AI
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Service

1. **Start Ollama (in separate terminal)**
   ```bash
   ollama serve
   ```

2. **Start the API server**
   ```bash
   cd /Users/bas/Developer/IGW/AI/venv
   uvicorn main:app --reload --host 0.0.0.0 --port 8001
   ```

## API Endpoints

### Health Check
```
GET /health
```
Check service status and Ollama connection.

### Extract Contract Data
```
POST /extract
Content-Type: multipart/form-data
Body: file (PDF)
```

Response format:
```json
{
  "extracted": {
    "contract_type": "Kontrak",
    "contract_number": "CN-2024-001", 
    "contract_name": "Software License Agreement",
    "department": "IT Department",
    "contract_date": "2024-01-15",
    "start_date": "2024-02-01",
    "end_date": "2025-01-31",
    "ats_amount": 50000000,
    "jsl_amount": 0,
    "subscription_amount": 12000000,
    "category": "Software",
    "sub_category": "License",
    "item": "Enterprise Software License",
    "vendor": "PT Software Indonesia",
    "pic_user_name": "John Doe",
    "pic_ipm_name": "Jane Smith",
    "notes": "Annual renewal contract"
  },
  "fileMeta": {
    "original_name": "contract.pdf",
    "mime_type": "application/pdf",
    "size": 1024000,
    "file_path": ""
  },
  "raw_text": "OCR extracted text..."
}
```

### Test OCR Only
```
POST /test-ocr
Content-Type: multipart/form-data
Body: file (PDF)
```

Returns OCR text extraction without LLM processing.

## Troubleshooting

1. **Ollama Connection Failed**
   - Make sure Ollama is running: `ollama serve`
   - Check if Mistral model is available: `ollama list`

2. **OCR Errors**
   - Verify Tesseract installation: `tesseract --version`
   - Check language packs: `tesseract --list-langs`

3. **PDF Processing Errors**
   - Verify Poppler installation
   - Check PDF file is not corrupted

## Frontend Integration

The service is designed to work with the contract management frontend. Make sure to update the frontend API URL to point to this service:

```javascript
// In your frontend environment variables
NEXT_PUBLIC_AI_API_URL=http://localhost:8001
```
