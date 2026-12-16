#!/bin/bash

# Quick start script for heat pump forecasting system

set -e

echo "======================================"
echo "Heat Pump Forecasting - Quick Start"
echo "======================================"
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Check if .env exists
if [ ! -f ".env" ]; then
    echo ""
    echo "⚠️  WARNING: .env file not found!"
    echo "Copying .env.example to .env..."
    cp .env.example .env
    echo ""
    echo "❌ Please edit .env and add your API credentials!"
    echo "   nano .env"
    echo ""
    exit 1
fi

# Create necessary directories
echo "Creating directories..."
mkdir -p logs data/models data/raw data/processed

# Check if model exists
if [ ! -f "data/models/mamba_model.pt" ]; then
    echo ""
    echo "⚠️  WARNING: Model not found at data/models/mamba_model.pt"
    echo "You need to train a model first:"
    echo "  python scripts/train_model.py --start-date 2025-01-01 --end-date 2025-06-01"
    echo ""
fi

# Run tests
echo "Running tests..."
if pytest tests/ -v --tb=short; then
    echo "✅ Tests passed!"
else
    echo "❌ Tests failed. Please fix issues before running the API."
    exit 1
fi

echo ""
echo "======================================"
echo "✅ Setup complete!"
echo "======================================"
echo ""
echo "To start the API server:"
echo "  Development: uvicorn src.api.main:app --reload"
echo "  Production:  uvicorn src.api.main:app --workers 4"
echo ""
echo "To start with Docker:"
echo "  docker-compose up -d"
echo ""
echo "API will be available at:"
echo "  - API: http://localhost:8000"
echo "  - Docs: http://localhost:8000/docs"
echo "  - Health: http://localhost:8000/health"
echo ""
