#!/bin/bash

echo "🛠️  Setting up AI Contract Extraction Service"

# Check if we're in the right directory
if [ ! -f "main.py" ]; then
    echo "❌ Please run this from the AI directory"
    exit 1
fi

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
echo "📋 Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "🏗️  Creating virtual environment..."
    python3 -m venv venv
fi

# Activate and install dependencies
echo "� Installing dependencies..."
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Check system dependencies
echo "� Checking system dependencies..."

if ! command -v tesseract &> /dev/null; then
    echo "⚠️  Tesseract not found. Please install:"
    echo "   brew install tesseract tesseract-lang"
fi

if ! command -v pdftoppm &> /dev/null; then
    echo "⚠️  Poppler not found. Please install:"
    echo "   brew install poppler"
fi

echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Install system dependencies if needed"
echo "2. Start Ollama: ollama serve"
echo "3. Pull model: ollama pull mistral"
echo "4. Run service: ./run.sh"
echo "   sudo apt install poppler-utils  # Ubuntu"
echo ""
echo "3. Install and start Ollama:"
echo "   curl -fsSL https://ollama.com/install.sh | sh"
echo "   ollama serve"
echo "   ollama pull mistral"
echo ""
echo "4. Run the service:"
echo "   ./start.sh"
