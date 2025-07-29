# Contributing to Langfuse Python SDK v3 Demo

Thank you for your interest in contributing to this demo! This project showcases the capabilities of Langfuse SDK v3.

## Guidelines

### Code Style
- Use `ruff` for linting and formatting
- Follow PEP 8 conventions
- Add type hints where appropriate

### SDK v3 Requirements
**Important**: This repository exclusively uses Langfuse SDK v3. All contributions must:
- Use v3 context managers (`start_as_current_span`, `start_as_current_generation`)
- Avoid v2 methods (`langfuse.trace()`, `trace.span()`, etc.)
- Follow OpenTelemetry patterns

### Development Setup
1. Fork the repository
2. Create a virtual environment: `python -m venv .venv`
3. Activate it: `source .venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and add your API keys

### Testing
- Add tests for new features in `tests/`
- Run tests with: `pytest tests/`
- Ensure all tests pass before submitting PR

### Pull Request Process
1. Update the README.md with details of changes if needed
2. Ensure your code passes linting: `ruff check .`
3. Update documentation and examples
4. Submit PR with clear description of changes

## Questions?
Feel free to open an issue for any questions or concerns!