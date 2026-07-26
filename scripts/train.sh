#!/bin/bash
set -e

source venv/bin/activate
echo "Starting training..."
python -m training.train "$@"
