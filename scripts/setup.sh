#!/bin/bash
set -e

echo "=== Image Moderation System Setup ==="

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/train/safe data/train/unsafe
mkdir -p data/val/safe data/val/unsafe
mkdir -p data/test/safe data/test/unsafe
mkdir -p models uploads

# Copy .env.example if .env doesn't exist
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "Created .env file from .env.example"
    echo "Please edit .env with your Supabase credentials"
fi

echo ""
echo "=== Setup Complete ==="
echo "Next steps:"
echo "1. Edit .env with your Supabase URL and service role key"
echo "2. Place your dataset in data/train/, data/val/, data/test/ (organized by class folders)"
echo "3. Run: python -m training.train"
echo "4. Run: ./scripts/serve.sh"
