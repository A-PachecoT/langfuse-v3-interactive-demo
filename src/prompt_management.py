from typing import Any, Dict, List

from langfuse import Langfuse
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


class PromptManager:
    """Demonstrates Langfuse prompt management features"""

    def __init__(self):
        self.langfuse = langfuse
        self.client = client

    def use_managed_prompt(self, prompt_name: str, variables: Dict[str, Any] = None):
        """Fetch and use a prompt from Langfuse"""
        with self.langfuse.start_as_current_span(
            name="managed-prompt-example"
        ) as span:
            # Set tags on trace
            span.update_trace(tags=["prompt-management", "demo"])

            try:
                # Fetch prompt from Langfuse
                prompt = self.langfuse.get_prompt(prompt_name)

                # Compile prompt with variables
                compiled_prompt = prompt.compile(**variables) if variables else prompt.compile()

                # Log prompt usage event
                span.update(
                    metadata={
                        "prompt_name": prompt_name,
                        "prompt_version": prompt.version,
                        "variables": variables
                    }
                )

                # Use the prompt with OpenAI
                with self.langfuse.start_as_current_generation(
                    name="prompt-execution",
                    model=prompt.config.model if hasattr(prompt.config, 'model') else "gpt-3.5-turbo",
                    input=compiled_prompt,
                    prompt=prompt
                ) as generation:
                    response = self.client.chat.completions.create(
                        model=prompt.config.model if hasattr(prompt.config, 'model') else "gpt-3.5-turbo",
                        messages=compiled_prompt if isinstance(compiled_prompt, list) else [{"role": "user", "content": compiled_prompt}],
                        temperature=prompt.config.temperature if hasattr(prompt.config, 'temperature') else 0.7,
                        max_tokens=prompt.config.max_tokens if hasattr(prompt.config, 'max_tokens') else 150
                    )

                    output = response.choices[0].message.content

                    generation.update(
                        output=output,
                        usage_details={
                            "total_tokens": response.usage.total_tokens if response.usage else 0,
                            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                            "completion_tokens": response.usage.completion_tokens if response.usage else 0
                        }
                    )

                trace_id = self.langfuse.get_current_trace_id()
                return output, trace_id

            except Exception as e:
                span.update(
                    level="ERROR",
                    metadata={"error": str(e)}
                )
                # Fallback to local prompt
                return self._use_local_prompt(prompt_name, variables)

    def _use_local_prompt(self, prompt_name: str, variables: Dict[str, Any]):
        """Fallback to local prompts when Langfuse prompts aren't available"""
        local_prompts = {
            "customer-support": {
                "system": "You are a helpful customer support agent. Be polite, professional, and solution-oriented.",
                "user": "Customer query: {query}\n\nPlease provide a helpful response."
            },
            "code-reviewer": {
                "system": "You are an expert code reviewer. Analyze the code for bugs, performance issues, and best practices.",
                "user": "Review this code:\n```{language}\n{code}\n```"
            },
            "creative-writer": {
                "system": "You are a creative writer. Write engaging and imaginative content.",
                "user": "Write a {style} about: {topic}"
            }
        }

        trace_id = self.langfuse.get_current_trace_id()

        if prompt_name not in local_prompts:
            return f"Prompt '{prompt_name}' not found", trace_id

        prompt_template = local_prompts[prompt_name]

        # Format the prompt with variables
        messages = []
        if "system" in prompt_template:
            messages.append({"role": "system", "content": prompt_template["system"]})

        user_content = prompt_template["user"]
        if variables:
            user_content = user_content.format(**variables)
        messages.append({"role": "user", "content": user_content})

        with self.langfuse.start_as_current_generation(
            name="local-prompt-execution",
            model="gpt-3.5-turbo",
            input=messages
        ) as generation:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                temperature=0.7,
                max_tokens=200
            )

            output = response.choices[0].message.content

            generation.update(
                output=output,
                usage_details={
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0
                }
            )

        return output, trace_id

    def ab_test_prompts(self, prompt_a: str, prompt_b: str, test_cases: List[Dict[str, Any]]):
        """Demonstrate A/B testing of prompts"""
        with self.langfuse.start_as_current_span(
            name="prompt-ab-test"
        ) as trace_span:
            trace_span.update_trace(tags=["ab-testing", "prompt-optimization", "demo"])

            results = {"prompt_a": [], "prompt_b": []}

            for i, test_case in enumerate(test_cases):
                # Test Prompt A
                with self.langfuse.start_as_current_span(
                    name=f"test-{i}-prompt-a",
                    metadata={"test_case": test_case, "variant": "A"}
                ) as span_a:
                    response_a = self.client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[
                            {"role": "system", "content": prompt_a},
                            {"role": "user", "content": test_case["input"]}
                        ],
                        temperature=0.3,
                        max_tokens=100
                    )

                    output_a = response_a.choices[0].message.content
                    span_a.update(output=output_a)

                # Test Prompt B
                with self.langfuse.start_as_current_span(
                    name=f"test-{i}-prompt-b",
                    metadata={"test_case": test_case, "variant": "B"}
                ) as span_b:
                    response_b = self.client.chat.completions.create(
                        model="gpt-3.5-turbo",
                        messages=[
                            {"role": "system", "content": prompt_b},
                            {"role": "user", "content": test_case["input"]}
                        ],
                        temperature=0.3,
                        max_tokens=100
                    )

                    output_b = response_b.choices[0].message.content
                    span_b.update(output=output_b)

                # Score based on test criteria
                score_a = self._evaluate_response(output_a, test_case.get("expected_keywords", []))
                score_b = self._evaluate_response(output_b, test_case.get("expected_keywords", []))

                results["prompt_a"].append({"output": output_a, "score": score_a})
                results["prompt_b"].append({"output": output_b, "score": score_b})

            # Calculate average scores
            avg_score_a = sum(r["score"] for r in results["prompt_a"]) / len(results["prompt_a"])
            avg_score_b = sum(r["score"] for r in results["prompt_b"]) / len(results["prompt_b"])

            self.langfuse.score_current_trace(name="prompt_a_avg_score", value=avg_score_a)
            self.langfuse.score_current_trace(name="prompt_b_avg_score", value=avg_score_b)
            self.langfuse.score_current_trace(
                name="winner",
                value=1 if avg_score_a > avg_score_b else 0,
                comment=f"Prompt {'A' if avg_score_a > avg_score_b else 'B'} performed better"
            )

            trace_id = self.langfuse.get_current_trace_id()

            return {
                "prompt_a": {"results": results["prompt_a"], "average_score": avg_score_a},
                "prompt_b": {"results": results["prompt_b"], "average_score": avg_score_b},
                "winner": "A" if avg_score_a > avg_score_b else "B",
                "trace_id": trace_id
            }

    def _evaluate_response(self, response: str, expected_keywords: List[str]) -> float:
        """Simple keyword-based evaluation"""
        if not expected_keywords:
            return 0.5

        response_lower = response.lower()
        matches = sum(1 for keyword in expected_keywords if keyword.lower() in response_lower)
        return matches / len(expected_keywords)


if __name__ == "__main__":
    pm = PromptManager()

    print("🎯 Prompt Management Demo")
    print("-" * 50)

    # Example 1: Using managed prompts (with fallback)
    print("\n1. Managed Prompt Example:")
    response, trace_id = pm.use_managed_prompt(
        "customer-support",
        {"query": "My order hasn't arrived yet and it's been 10 days."}
    )
    print(f"Response: {response}")
    print(f"Trace: {settings.langfuse_host}/trace/{trace_id}")

    # Example 2: A/B Testing Prompts
    print("\n\n2. A/B Testing Example:")
    print("-" * 30)

    prompt_a = "You are a technical support agent. Be precise and technical in your responses."
    prompt_b = "You are a friendly support agent. Use simple language and be empathetic."

    test_cases = [
        {
            "input": "Why is my computer running slow?",
            "expected_keywords": ["memory", "disk", "processes", "performance"]
        },
        {
            "input": "I can't connect to WiFi",
            "expected_keywords": ["router", "password", "network", "connection"]
        }
    ]

    results = pm.ab_test_prompts(prompt_a, prompt_b, test_cases)

    print(f"Prompt A Average Score: {results['prompt_a']['average_score']:.2f}")
    print(f"Prompt B Average Score: {results['prompt_b']['average_score']:.2f}")
    print(f"Winner: Prompt {results['winner']}")
    print(f"\nView detailed results at: {settings.langfuse_host}/trace/{results['trace_id']}")
