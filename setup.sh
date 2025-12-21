#!/bin/bash
# Setup script for poultry farm CCTV analysis system

set -e

echo "=================================================="
echo "Poultry Farm CCTV Analysis - Setup"
echo "=================================================="

# Check Python version
echo ""
echo "Checking Python version..."
python --version

if ! python -c "import sys; assert sys.version_info >= (3, 8)" 2>/dev/null; then
    echo "ERROR: Python 3.8+ required"
    exit 1
fi

echo "✓ Python version OK"

# Create virtual environment (optional but recommended)
if [ "$1" == "--venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python -m venv venv
    
    # Activate venv based on OS
    if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
        source venv/Scripts/activate
    else
        source venv/bin/activate
    fi
    
    echo "✓ Virtual environment created and activated"
fi

# Install dependencies
echo ""
echo "Installing dependencies (this may take a few minutes)..."
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

echo "✓ Dependencies installed"

# Create directories
echo ""
echo "Creating output directories..."
mkdir -p outputs data tests
echo "✓ Directories created"

# Download YOLOv8 weights (optional, happens automatically on first run)
echo ""
echo "Downloading YOLOv8 weights (on first API request)..."
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')" 2>/dev/null || echo "Will download on first request"

echo ""
echo "=================================================="
echo "Setup complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Place your video file in 'data/' directory"
echo "2. Run API server: python app.py"
echo "3. Or run example: python example_usage.py"
echo ""
echo "For API documentation:"
echo "   http://localhost:8000/docs"
echo ""
