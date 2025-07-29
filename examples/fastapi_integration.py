"""
FastAPI Integration with Langfuse

This example shows how to integrate Langfuse with a FastAPI application
for production-ready LLM APIs with full observability.
"""

import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from langfuse import Langfuse
from langfuse.decorators import observe
from openai import OpenAI
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings

# Initialize FastAPI app
app = FastAPI(title="Langfuse Demo API", version="1.0.0")

# Initialize clients
langfuse = Langfuse(
    public_key=settings.langfuse_public_key,
    secret_key=settings.langfuse_secret_key,
    host=settings.langfuse_host
)

client = OpenAI(api_key=settings.openai_api_key)


# Pydantic models
class ChatRequest(BaseModel):
    message: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 150


class ChatResponse(BaseModel):
    response: str
    trace_id: str
    usage: Optional[Dict[str, int]] = None


class SummarizeRequest(BaseModel):
    text: str
    style: str = "concise"  # concise, detailed, bullet_points
    max_length: int = 200


class SummarizeResponse(BaseModel):
    summary: str
    compression_ratio: float
    trace_id: str


class FeedbackRequest(BaseModel):
    trace_id: str
    score: float  # 0-1
    comment: Optional[str] = None


# API Endpoints
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Langfuse Demo API",
        "langfuse_host": settings.langfuse_host
    }


@app.post("/chat", response_model=ChatResponse)
@observe()
async def chat_endpoint(request: ChatRequest):
    """Chat endpoint with full Langfuse tracing"""
    try:
        # Get Langfuse client
        langfuse = get_client()

        # Update trace with request metadata
        langfuse.update_current_trace(
            name="api-chat",
            user_id=request.user_id,
            session_id=request.session_id,
            tags=["api", "chat"],
            metadata={
                "endpoint": "/chat",
                "temperature": request.temperature,
                "max_tokens": request.max_tokens
            }
        )

        # Generate response
        response = await generate_chat_response(
            request.message,
            request.temperature,
            request.max_tokens
        )

        # Get trace ID
        trace_id = langfuse.get_current_trace_id()

        return ChatResponse(
            response=response["content"],
            trace_id=trace_id,
            usage=response.get("usage")
        )

    except Exception as e:
        langfuse = get_client()
        langfuse.update_current_span(
            level="ERROR",
            metadata={"error": str(e)}
        )
        raise HTTPException(status_code=500, detail=str(e))


@observe()
async def generate_chat_response(message: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    """Generate chat response with tracing"""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": message}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )

    usage = {
        "total_tokens": response.usage.total_tokens,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens
    } if response.usage else None

    # Score based on response length
    langfuse = get_client()
    quality_score = min(len(response.choices[0].message.content) / 100, 1.0)
    langfuse.score_current_trace(
        name="response_quality",
        value=quality_score,
        comment="Based on response length"
    )

    return {
        "content": response.choices[0].message.content,
        "usage": usage
    }


@app.post("/summarize", response_model=SummarizeResponse)
@observe()
async def summarize_endpoint(request: SummarizeRequest):
    """Text summarization with style options"""
    try:
        langfuse = get_client()
        langfuse.update_current_trace(
            name="api-summarize",
            tags=["api", "summarization"],
            metadata={
                "style": request.style,
                "input_length": len(request.text),
                "max_length": request.max_length
            }
        )

        # Create style-specific prompt
        style_prompts = {
            "concise": "Create a very brief summary in 1-2 sentences.",
            "detailed": "Create a comprehensive summary covering all key points.",
            "bullet_points": "Create a summary using bullet points for key information."
        }

        system_prompt = f"You are a summarization expert. {style_prompts.get(request.style, style_prompts['concise'])}"

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Summarize this text:\n\n{request.text}"}
            ],
            temperature=0.3,
            max_tokens=request.max_length
        )

        summary = response.choices[0].message.content
        compression_ratio = len(summary) / len(request.text)

        # Add scores
        langfuse = get_client()
        langfuse.score_current_trace(
            name="compression_ratio",
            value=compression_ratio,
            comment=f"Summary is {compression_ratio:.1%} of original"
        )

        trace_id = langfuse.get_current_trace_id()

        return SummarizeResponse(
            summary=summary,
            compression_ratio=compression_ratio,
            trace_id=trace_id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def feedback_endpoint(request: FeedbackRequest, background_tasks: BackgroundTasks):
    """Submit feedback for a trace"""
    try:
        # Add background task to update trace score
        background_tasks.add_task(
            update_trace_score,
            request.trace_id,
            request.score,
            request.comment
        )

        return {
            "status": "accepted",
            "message": "Feedback will be processed",
            "trace_id": request.trace_id
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def update_trace_score(trace_id: str, score: float, comment: Optional[str]):
    """Background task to update trace score"""
    try:
        langfuse.score(
            trace_id=trace_id,
            name="user_feedback",
            value=score,
            comment=comment,
            data_type="NUMERIC"
        )
    except Exception as e:
        print(f"Error updating score: {e}")


@app.get("/stats")
async def stats_endpoint():
    """Get API usage statistics"""
    # In production, you'd query from database or Langfuse API
    return {
        "message": "Stats would be fetched from Langfuse API",
        "dashboard_url": f"{settings.langfuse_host}/dashboard"
    }


# Middleware for request tracking
@app.middleware("http")
async def track_requests(request, call_next):
    """Track all API requests"""
    start_time = datetime.now()

    # Process request
    response = await call_next(request)

    # Log request metadata (in production, send to Langfuse)
    duration = (datetime.now() - start_time).total_seconds()

    # Add custom headers
    response.headers["X-Processing-Time"] = str(duration)
    response.headers["X-Langfuse-Host"] = settings.langfuse_host

    return response


def main():
    """Run the FastAPI server"""
    print("🚀 Starting Langfuse Demo API")
    print(f"📊 Connected to Langfuse at: {settings.langfuse_host}")
    print("🌐 API docs available at: http://localhost:8000/docs")

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
