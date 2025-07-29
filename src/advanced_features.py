import asyncio
import time
from datetime import datetime
from typing import Any, Dict, List

from langfuse import Langfuse, get_client, observe
from langfuse.openai import openai

from config import settings

# Initialize clients
langfuse = Langfuse(
    public_key=settings.langfuse_public_key,
    secret_key=settings.langfuse_secret_key,
    host=settings.langfuse_host
)

# Patch OpenAI with Langfuse
openai.api_key = settings.openai_api_key
client = openai.Client(api_key=settings.openai_api_key)


class AdvancedFeatures:
    """Demonstrates advanced Langfuse features"""

    def __init__(self):
        self.langfuse = langfuse
        self.client = client

    @observe()
    def multi_step_agent(self, task: str, session_id: str = None):
        """Demonstrate complex agent with multiple steps"""
        # Get the Langfuse client
        langfuse = get_client()

        # Update the current trace
        langfuse.update_current_trace(
            name="multi-step-agent",
            session_id=session_id,
            tags=["agent", "multi-step", "demo"],
            metadata={"task": task}
        )

        # Step 1: Task Planning
        plan = self._plan_task(task)

        # Step 2: Execute each step
        results = []
        for i, step in enumerate(plan):
            result = self._execute_step(step, i + 1)
            results.append(result)

            # Add intermediate score
            langfuse.score_current_trace(
                name=f"step_{i+1}_success",
                value=1 if result["success"] else 0
            )

        # Step 3: Synthesize results
        final_output = self._synthesize_results(task, results)

        # Final scoring
        langfuse.score_current_trace(
            name="overall_success",
            value=sum(1 for r in results if r["success"]) / len(results)
        )

        return final_output

    @observe()
    def _plan_task(self, task: str) -> List[str]:
        """Plan the task into steps"""
        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Break down tasks into 3-5 concrete steps."},
                {"role": "user", "content": f"Task: {task}\n\nBreak this down into steps:"}
            ],
            temperature=0.3
        )

        steps_text = response.choices[0].message.content
        steps = [s.strip() for s in steps_text.split("\n") if s.strip() and s[0].isdigit()]

        # Update current span metadata
        langfuse = get_client()
        langfuse.update_current_span(
            metadata={"steps_count": len(steps)}
        )

        return steps

    @observe()
    def _execute_step(self, step: str, step_number: int) -> Dict[str, Any]:
        """Execute a single step"""
        langfuse = get_client()
        langfuse.update_current_span(
            name=f"execute-step-{step_number}",
            metadata={"step": step}
        )

        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Execute the given step and provide a result."},
                {"role": "user", "content": step}
            ],
            temperature=0.5,
            max_tokens=150
        )

        result = response.choices[0].message.content

        return {
            "step": step,
            "result": result,
            "success": True,
            "timestamp": datetime.now().isoformat()
        }

    @observe()
    def _synthesize_results(self, task: str, results: List[Dict[str, Any]]) -> str:
        """Synthesize all results into final output"""
        results_text = "\n".join([f"{r['step']}: {r['result']}" for r in results])

        response = self.client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Synthesize the step results into a coherent final answer."},
                {"role": "user", "content": f"Original task: {task}\n\nStep results:\n{results_text}\n\nFinal synthesis:"}
            ],
            temperature=0.3
        )

        return response.choices[0].message.content

    def parallel_processing_demo(self, queries: List[str]):
        """Demonstrate parallel processing with proper tracing"""
        with self.langfuse.start_as_current_span(
            name="parallel-processing",
            metadata={"query_count": len(queries)}
        ) as root_span:
            # Set tags on trace
            root_span.update_trace(tags=["parallel", "batch", "demo"])

            async def process_query(query: str, index: int):
                # Create manual span for async processing
                span = root_span.start_span(
                    name=f"process-query-{index}",
                    metadata={"query": query}
                )

                # Simulate processing
                start_time = time.time()

                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": query}],
                    temperature=0.5,
                    max_tokens=50
                )

                result = response.choices[0].message.content
                processing_time = time.time() - start_time

                span.update(
                    output=result,
                    metadata={"processing_time": processing_time}
                )
                span.end()

                return {"query": query, "result": result, "time": processing_time}

            async def run_parallel():
                tasks = [process_query(q, i) for i, q in enumerate(queries)]
                return await asyncio.gather(*tasks)

            # Run queries in parallel
            results = asyncio.run(run_parallel())

            # Calculate metrics
            total_time = sum(r["time"] for r in results)
            avg_time = total_time / len(results)

            root_span.score_trace(name="avg_processing_time", value=avg_time)
            root_span.score_trace(name="total_queries", value=len(queries))

            trace_id = root_span.trace_id

            return results, trace_id

    def custom_metrics_demo(self, text: str):
        """Demonstrate custom metrics and metadata"""
        with self.langfuse.start_as_current_span(
            name="custom-metrics",
            metadata={
                "text_length": len(text),
                "word_count": len(text.split()),
                "timestamp": datetime.now().isoformat()
            }
        ) as root_span:
            # Set tags on trace
            root_span.update_trace(tags=["metrics", "analysis", "demo"])

            # Analyze text complexity
            with root_span.start_as_current_span(name="analyze-complexity") as complexity_span:
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "Analyze text complexity and provide metrics."},
                        {"role": "user", "content": f"Analyze this text:\n{text}\n\nProvide: readability score (0-100), sentiment (-1 to 1), and topic."}
                    ],
                    temperature=0.2
                )

                analysis = response.choices[0].message.content
                complexity_span.update(output=analysis)

            # Extract metrics (simplified)
            import re

            readability_match = re.search(r'readability.*?(\d+)', analysis, re.I)
            sentiment_match = re.search(r'sentiment.*?([-\d.]+)', analysis, re.I)

            readability = int(readability_match.group(1)) if readability_match else 50
            sentiment = float(sentiment_match.group(1)) if sentiment_match else 0

            # Add custom scores
            root_span.score_trace(name="readability", value=readability / 100, comment="Normalized readability score")
            root_span.score_trace(name="sentiment", value=(sentiment + 1) / 2, comment="Normalized sentiment")
            root_span.score_trace(name="text_length", value=len(text))

            # Add metadata for milestones
            if readability > 70:
                root_span.update(metadata={"high_readability": True, "readability_score": readability})

            if abs(sentiment) > 0.5:
                root_span.update(
                    metadata={
                        "strong_sentiment": True,
                        "sentiment_value": sentiment,
                        "sentiment_type": "positive" if sentiment > 0 else "negative"
                    }
                )

            trace_id = root_span.trace_id

            return {
                "analysis": analysis,
                "metrics": {
                    "readability": readability,
                    "sentiment": sentiment,
                    "text_length": len(text),
                    "word_count": len(text.split())
                },
                "trace_id": trace_id
            }

    def session_tracking_demo(self, user_id: str, messages: List[str]):
        """Demonstrate session tracking across multiple interactions"""
        session_id = f"session-{user_id}-{int(time.time())}"

        responses = []

        for i, message in enumerate(messages):
            with self.langfuse.start_as_current_span(
                name="chat-interaction",
                metadata={
                    "message_index": i,
                    "session_length": i + 1
                }
            ) as span:
                # Set trace attributes
                span.update_trace(
                    session_id=session_id,
                    user_id=user_id,
                    tags=["chat", "session", "demo"]
                )

                # Process message
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "user", "content": message}
                    ],
                    temperature=0.7,
                    max_tokens=100
                )

                answer = response.choices[0].message.content

                # Track engagement
                span.score_trace(
                    name="response_quality",
                    value=min(len(answer) / 100, 1),  # Simple quality metric
                    comment="Based on response length"
                )

                trace_id = span.trace_id

                responses.append({
                    "message": message,
                    "response": answer,
                    "trace_id": trace_id
                })

        return {
            "session_id": session_id,
            "user_id": user_id,
            "interactions": responses,
            "session_url": f"{settings.langfuse_host}/sessions/{session_id}"
        }


if __name__ == "__main__":
    features = AdvancedFeatures()

    print("🚀 Advanced Features Demo")
    print("-" * 50)

    # Example 1: Multi-step Agent
    print("\n1. Multi-Step Agent:")
    result = features.multi_step_agent(
        "Create a marketing strategy for a new AI-powered fitness app",
        session_id="demo-agent-session"
    )
    print(f"Agent Output: {result[:200]}...")

    # Example 2: Parallel Processing
    print("\n\n2. Parallel Processing:")
    queries = [
        "What is machine learning?",
        "Explain quantum computing",
        "Define blockchain technology",
        "What is edge computing?"
    ]

    results, trace_id = features.parallel_processing_demo(queries)
    print(f"Processed {len(results)} queries in parallel")
    print(f"View trace: {settings.langfuse_host}/trace/{trace_id}")

    # Example 3: Custom Metrics
    print("\n\n3. Custom Metrics:")
    sample_text = """
    Artificial intelligence is rapidly transforming industries worldwide. 
    From healthcare to finance, AI applications are improving efficiency and 
    enabling new capabilities that were previously impossible.
    """

    metrics_result = features.custom_metrics_demo(sample_text)
    print(f"Metrics: {metrics_result['metrics']}")
    print(f"View analysis: {settings.langfuse_host}/trace/{metrics_result['trace_id']}")

    # Example 4: Session Tracking
    print("\n\n4. Session Tracking:")
    session_result = features.session_tracking_demo(
        user_id="demo-user-123",
        messages=[
            "Hi, I need help with Python",
            "Can you explain decorators?",
            "Show me an example",
            "Thanks, that's helpful!"
        ]
    )
    print(f"Session created with {len(session_result['interactions'])} interactions")
    print(f"View session: {session_result['session_url']}")
