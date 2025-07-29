from typing import Dict, List

from langfuse import Langfuse
from langfuse.openai import openai

from config import settings

# Initialize Langfuse
langfuse = Langfuse(
    public_key=settings.langfuse_public_key,
    secret_key=settings.langfuse_secret_key,
    host=settings.langfuse_host
)

# Patch OpenAI with Langfuse
openai.api_key = settings.openai_api_key
client = openai.Client(api_key=settings.openai_api_key)


class ChatApplication:
    def __init__(self):
        self.client = client
        self.conversation_history: List[Dict[str, str]] = []

    def chat(self, user_input: str, session_id: str = None, user_id: str = None):
        """Basic chat with observability"""
        # Add user message to history
        self.conversation_history.append({"role": "user", "content": user_input})

        # Create trace context using SDK v3
        with langfuse.start_as_current_span(
            name="chat-conversation",
            input={"user_input": user_input},
            metadata={
                "app_version": "1.0.0",
                "conversation_length": len(self.conversation_history)
            }
        ) as span:
            # Update trace attributes
            span.update_trace(
                session_id=session_id,
                user_id=user_id
            )

            # Create nested generation for OpenAI call
            with langfuse.start_as_current_generation(
                name="openai-chat",
                model="gpt-3.5-turbo",
                input=self.conversation_history
            ) as generation:
                # Make the API call
                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=self.conversation_history,
                    temperature=0.7,
                    max_tokens=150
                )

                # Extract response
                assistant_message = response.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": assistant_message})

                # Update generation with output and usage
                generation.update(
                    output=assistant_message,
                    usage_details={
                        "total_tokens": response.usage.total_tokens if response.usage else 0,
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0
                    }
                )

            # Update span output
            span.update(
                output=assistant_message,
                metadata={
                    "response_length": len(assistant_message),
                    "total_tokens": response.usage.total_tokens if response.usage else None
                }
            )

            return assistant_message

    def summarize_text(self, text: str, trace_id: str = None):
        """Summarize text with custom scoring"""
        # Use SDK v3 context manager
        with langfuse.start_as_current_span(
            name="text-summarization",
            input={"text": text[:200] + "..." if len(text) > 200 else text},
            trace_context={"trace_id": trace_id} if trace_id else None
        ) as span:
            # Set tags on the trace
            span.update_trace(tags=["summarization", "demo"])
            # Create generation for LLM call
            with langfuse.start_as_current_generation(
                name="summarize-generation",
                model="gpt-3.5-turbo",
                input=text,
                metadata={"task": "summarization"}
            ) as generation:
                messages = [
                    {"role": "system", "content": "You are a helpful assistant that creates concise summaries."},
                    {"role": "user", "content": f"Please summarize the following text:\n\n{text}"}
                ]

                response = self.client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=messages,
                    temperature=0.3,
                    max_tokens=200
                )

                summary = response.choices[0].message.content

                # Update generation with output and usage
                generation.update(
                    output=summary,
                    usage_details={
                        "total_tokens": response.usage.total_tokens if response.usage else 0,
                        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                        "completion_tokens": response.usage.completion_tokens if response.usage else 0
                    }
                )

            # Calculate custom scores
            compression_ratio = len(summary) / len(text)

            # Add scores to the trace
            trace_id = langfuse.get_current_trace_id()

            langfuse.score_current_trace(
                name="compression_ratio",
                value=compression_ratio,
                comment=f"Summary is {compression_ratio:.1%} of original length"
            )

            if compression_ratio < 0.3:
                langfuse.score_current_trace(name="conciseness", value=1, comment="Very concise summary")
            elif compression_ratio < 0.5:
                langfuse.score_current_trace(name="conciseness", value=0.7, comment="Moderately concise")
            else:
                langfuse.score_current_trace(name="conciseness", value=0.3, comment="Could be more concise")

            # Update span output
            span.update(output=summary)

            return summary, trace_id


if __name__ == "__main__":
    # Demo the chat application
    chat_app = ChatApplication()

    print("🤖 Langfuse Chat Demo")
    print("-" * 50)

    # Example 1: Basic chat
    response = chat_app.chat(
        "What are the benefits of using observability in LLM applications?",
        session_id="demo-session-001",
        user_id="demo-user"
    )
    print(f"Assistant: {response}\n")

    # Example 2: Text summarization with scoring
    sample_text = """
    Langfuse is an open-source LLM engineering platform that helps teams collaboratively debug, 
    analyze, and iterate on their LLM applications. It provides comprehensive observability features 
    including tracing, metrics, evaluations, and prompt management. Teams can track costs, latency, 
    and quality metrics across their LLM pipeline. The platform supports various LLM providers and 
    frameworks, making it easy to integrate into existing workflows. With features like session tracking, 
    user analytics, and custom scoring, Langfuse enables data-driven improvements to LLM applications.
    """

    print("\n📝 Text Summarization Demo")
    print("-" * 50)
    summary, trace_id = chat_app.summarize_text(sample_text)
    print(f"Summary: {summary}")
    print(f"\n✅ View trace at: {settings.langfuse_host}/trace/{trace_id}")
