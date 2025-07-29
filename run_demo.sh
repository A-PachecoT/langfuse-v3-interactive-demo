#!/bin/bash

# Activate virtual environment
source .venv/bin/activate

# Check if .env file exists
if [ ! -f .env ]; then
    echo "⚠️  .env file not found!"
    echo "Please copy .env.example to .env and add your API keys:"
    echo "cp .env.example .env"
    exit 1
fi

# Check if API keys are set
if grep -q "your_.*_key_here" .env; then
    echo "⚠️  Please update your API keys in .env file!"
    echo "You need to add:"
    echo "  - OpenAI API key"
    echo "  - Langfuse public key"
    echo "  - Langfuse secret key"
    exit 1
fi

echo "🚀 Starting Langfuse Demo..."
echo ""

# Run the main demo
python src/main.py