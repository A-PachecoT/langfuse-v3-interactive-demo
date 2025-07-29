# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Langfuse demonstration project showcasing LLM observability, evaluation, and prompt management capabilities. Langfuse is an open-source platform for tracking, analyzing, and optimizing LLM applications.

## Key Components

- **src/basic_chat.py**: Core chat functionality with Langfuse tracing
- **src/prompt_management.py**: A/B testing and prompt version management
- **src/evaluation.py**: Dataset creation and evaluation framework
- **src/advanced_features.py**: Complex agent workflows and parallel processing
- **src/main.py**: Interactive demo menu system
- **src/config.py**: Pydantic settings configuration

## Development Commands

### Setup Environment
```bash
# Create virtual environment (recommended with uv)
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env
# Add your OpenAI and Langfuse API keys to .env
```

### Run the Application
```bash
# Interactive demo menu
python src/main.py

# Or use the shell script
./run_demo.sh

# Quick test of core features
python test_demo.py
```

### Testing
```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_basic_functionality.py

# Run tests with verbose output
pytest -v
```

### Code Quality
```bash
# Run linting and formatting checks
ruff check .

# Apply fixes
ruff check --fix .

# Format code
ruff format .
```

## Architecture Notes

1. **Langfuse Integration Pattern**: All LLM calls are wrapped with Langfuse observability using the `@observe` decorator or explicit trace/span creation

2. **Session Management**: User interactions are grouped into sessions using `session_id` for tracking conversation flows

3. **Scoring System**: Custom scores (compression ratio, conciseness, accuracy) are attached to traces for evaluation

4. **Environment Configuration**: Uses Pydantic settings with `.env` file for API keys and configuration

5. **Error Handling**: The application checks for required environment variables on startup and provides clear setup instructions

## MCP Integration

The project includes `.mcp.json` for integrating Langfuse documentation as an MCP server, providing contextual help during development.