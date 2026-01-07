#!/bin/bash
# Neural Battle - Start Script

cd "$(dirname "$0")/backend"

echo "==================================="
echo "    Neural Battle Server"
echo "==================================="
echo ""

# Check dependencies
echo "Checking dependencies..."
python -c "import torch" 2>/dev/null || {
    echo "PyTorch not found. Installing..."
    pip install torch
}

python -c "import fastapi" 2>/dev/null || {
    echo "FastAPI not found. Installing..."
    pip install fastapi uvicorn[standard] websockets
}

echo ""
echo "Starting server..."
echo "Open http://localhost:8000 in your browser"
echo ""

python server.py
