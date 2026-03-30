#!/bin/bash

echo "🚀 Starting AI Contract Extraction Service"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Run ./setup.sh first"
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Quick dependency check
if ! python -c "import fastapi, uvicorn" 2>/dev/null; then
    echo "❌ Dependencies missing. Run ./setup.sh"
    exit 1
fi

# Check Ollama
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "⚠️  Ollama not running. Start with: ollama serve"
    echo "   Then run: ollama pull mistral"
    exit 1
fi

# Check Python dependencies
echo "🔍 Checking Python dependencies..."
MISSING_DEPS=()

if ! /Users/bas/Developer/IGW/AI/venv/bin/python -c "import pdf2image" 2>/dev/null; then
    MISSING_DEPS+=("pdf2image")
fi

if ! /Users/bas/Developer/IGW/AI/venv/bin/python -c "import pytesseract" 2>/dev/null; then
    MISSING_DEPS+=("pytesseract")
fi

if [ ${#MISSING_DEPS[@]} -ne 0 ]; then
    echo "❌ Missing dependencies: ${MISSING_DEPS[*]}"
    echo "   Please run: ./setup.sh"
    exit 1
fi

# Check system dependencies
echo "🔍 Checking system dependencies..."

if ! command -v tesseract &> /dev/null; then
    echo "❌ Tesseract OCR not installed."
    echo "   Please install: brew install tesseract tesseract-lang"
    exit 1
fi

if ! command -v pdftoppm &> /dev/null; then
    echo "❌ Poppler (pdftoppm) not installed."
    echo "   Please install: brew install poppler"
    exit 1
fi

# Check if Ollama is running
echo "🔍 Checking Ollama..."
if ! curl -s http://localhost:11434/api/tags > /dev/null; then
    echo "❌ Ollama is not running."
    echo "   Please start Ollama: ollama serve"
    echo "   Then install Mistral: ollama pull mistral"
    exit 1
fi

# Check if Mistral model is available
if ! curl -s http://localhost:11434/api/tags | grep -q "mistral"; then
    echo "⚠️  Mistral model not found. Installing..."
    ollama pull mistral
    if [ $? -ne 0 ]; then
        echo "❌ Failed to install Mistral model."
        exit 1
    fi
fi

echo "✅ All dependencies are ready!"
echo ""
echo "🌐 Starting FastAPI server..."
echo "   📡 API URL: http://127.0.0.1:8001"
echo "   🏥 Health Check: http://127.0.0.1:8001/health"
echo "   📖 API Docs: http://127.0.0.1:8001/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the server
cd /Users/bas/Developer/IGW/AI
/Users/bas/Developer/IGW/AI/venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
