# Langfuse Python SDK v3 Demo

[![Langfuse SDK v3](https://img.shields.io/badge/Langfuse%20SDK-v3-blue)](https://langfuse.com/docs/sdk/python/v3)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

A comprehensive demonstration of [Langfuse](https://langfuse.com) Python SDK v3 - showcasing the latest OpenTelemetry-based SDK for LLM observability, evaluation, and prompt management.

> **⚠️ Important**: This demo uses **Langfuse Python SDK v3 only**. For v2 examples, please refer to the [official documentation](https://langfuse.com/docs/sdk/python).

## 🌟 Features Demonstrated

### 1. **Observability & Tracing**
- Track every LLM call with detailed metrics (latency, tokens, costs)
- Hierarchical trace visualization showing nested operations
- Session tracking across multiple user interactions
- Custom metadata and tags for filtering

### 2. **Evaluation Framework**
- Create and manage evaluation datasets
- Run automated evaluations with custom scoring functions
- LLM-as-judge for quality assessment
- Track model performance over time

### 3. **Prompt Management**
- Version control for prompts
- A/B testing different prompt variations
- Dynamic prompt compilation with variables
- Fallback to local prompts when needed

### 4. **Advanced Features**
- Multi-step agent workflows with tracing
- Parallel processing with proper context propagation
- Custom scoring and metrics
- Real-time event streaming to Langfuse

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API key
- Langfuse account (free at [cloud.langfuse.com](https://cloud.langfuse.com))

### Installation

1. **Clone and setup:**
```bash
# Clone the repository
git clone https://github.com/A-PachecoT/langfuse-v3-interactive-demo.git
cd langfuse-v3-interactive-demo

# Create virtual environment with uv (recommended)
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

2. **Configure API keys:**
```bash
cp .env.example .env
# Edit .env with your API keys:
# - OPENAI_API_KEY
# - LANGFUSE_PUBLIC_KEY 
# - LANGFUSE_SECRET_KEY
```

3. **Run the interactive demo:**
```bash
./run_demo.sh
# or
python src/main.py
```

## 📁 Project Structure

```
langfuse-demo/
├── src/                    # Core application modules
│   ├── basic_chat.py      # Basic chat with observability
│   ├── prompt_management.py # Prompt versioning & A/B testing
│   ├── evaluation.py      # Evaluation framework
│   ├── advanced_features.py # Complex workflows
│   └── main.py           # Interactive demo menu
├── examples/              # Example integrations
│   ├── rag_pipeline.py   # RAG with document retrieval
│   └── fastapi_integration.py # Production API example
├── tests/                # Test cases
└── requirements.txt      # Python dependencies
```

## 🔧 Usage Examples

### Basic Chat with Tracing (SDK v3)
```python
from basic_chat import ChatApplication

chat_app = ChatApplication()
response = chat_app.chat(
    "What is Langfuse?",
    session_id="my-session",
    user_id="user-123"
)
# Uses v3 context managers: start_as_current_span, start_as_current_generation
```

### Text Summarization with Scoring (SDK v3)
```python
summary, trace_id = chat_app.summarize_text(long_text)
# View trace at: https://cloud.langfuse.com/trace/{trace_id}
# Uses v3 scoring: langfuse.score_current_trace()
```

### Prompt Management & A/B Testing (SDK v3)
```python
from prompt_management import PromptManager

pm = PromptManager()
results = pm.ab_test_prompts(
    prompt_a="Technical support agent prompt...",
    prompt_b="Friendly support agent prompt...",
    test_cases=[{"input": "Help!", "expected_keywords": ["solution"]}]
)
# Uses v3 OpenAI integration: from langfuse.openai import openai
```

### Evaluation with Datasets (SDK v3)
```python
from evaluation import EvaluationFramework, sentiment_classifier

evaluator = EvaluationFramework()
dataset = evaluator.create_dataset(
    name="sentiment-analysis",
    description="Customer feedback sentiment",
    items=[{"input": "Great product!", "expected_output": "positive"}]
)

results, run = evaluator.run_evaluation(
    dataset_name="sentiment-analysis",
    evaluation_fn=sentiment_classifier
)
# Uses v3 dataset runs: item.run() context manager
```

## 🔍 Key Concepts (SDK v3)

### SDK v3 Architecture
This demo exclusively uses the **OpenTelemetry-based Langfuse SDK v3**, which provides:
- **Better Developer Experience**: More intuitive API with context managers
- **OTEL Compatibility**: Automatic integration with OpenTelemetry instrumented libraries
- **Unified Context**: Seamless trace context propagation

### Traces and Observations
- **Trace**: OpenTelemetry trace representing an entire request/operation
- **Span**: A unit of work within a trace (using `start_as_current_span`)
- **Generation**: Specialized span for LLM calls (using `start_as_current_generation`)
- **Context Propagation**: Automatic parent-child relationships via OTEL context

### Scoring System (SDK v3)
- Custom metrics using `score_current_trace()` and `score_trace()`
- LLM-as-judge evaluations with proper span context
- Automated scoring based on expected outputs
- Aggregated scores for A/B testing

### Key SDK v3 Methods Used
- `langfuse.start_as_current_span()` - Create spans with context
- `langfuse.start_as_current_generation()` - Create LLM generations
- `langfuse.update_current_trace()` - Update trace attributes
- `langfuse.score_current_trace()` - Add scores to traces
- `from langfuse.openai import openai` - Automatic OpenAI tracing
- `@observe()` decorator - Function-level tracing
- `item.run()` - Dataset evaluation runs

## 🧪 Running Tests

```bash
# Run unit tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 🔗 Integration Examples

### FastAPI Integration
```bash
# Run the API server
python examples/fastapi_integration.py

# API will be available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### RAG Pipeline
```bash
# Run RAG demo with document retrieval
python examples/rag_pipeline.py
```

## 📊 Viewing Results

All traces are sent to your Langfuse project:
1. Log in to [Langfuse](https://cloud.langfuse.com)
2. Navigate to your project
3. View traces, sessions, and metrics
4. Analyze evaluation results

## 🛠️ Advanced Configuration

### Environment Variables
- `LANGFUSE_HOST`: Custom Langfuse instance URL
- `LANGFUSE_FLUSH_AT`: Batch size for trace uploads
- `LANGFUSE_FLUSH_INTERVAL`: Seconds between batch flushes
- `LANGFUSE_ENABLED`: Enable/disable tracing

### MCP Integration
The `.mcp.json` file configures the Langfuse documentation MCP server for use with Claude Code.

## 🤝 Contributing

Feel free to submit issues and enhancement requests! When contributing:
- Ensure all code uses Langfuse SDK v3 patterns
- Follow the existing code style (ruff formatting)
- Add tests for new features
- Update documentation as needed

## 📚 Resources

- [Langfuse Documentation](https://langfuse.com/docs)
- [Langfuse Python SDK](https://python.reference.langfuse.com)
- [OpenTelemetry Concepts](https://opentelemetry.io/docs/concepts/)

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Langfuse](https://langfuse.com) team for the excellent observability platform
- OpenTelemetry community for the robust tracing standards
- All contributors to the Langfuse Python SDK v3