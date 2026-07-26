#!/bin/bash
set -e

source venv/bin/activate
echo "Starting web server..."
python -m app.main
