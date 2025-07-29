import json
from datetime import datetime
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


class EvaluationFramework:
    """Demonstrates Langfuse evaluation features"""

    def __init__(self):
        self.langfuse = langfuse
        self.client = client

    def create_dataset(self, name: str, description: str, items: List[Dict[str, Any]]):
        """Create a dataset for evaluation"""
        # Create or get dataset
        dataset = self.langfuse.create_dataset(
            name=name,
            description=description,
            metadata={"created_at": datetime.now().isoformat()}
        )

        # Add items to dataset
        for item in items:
            self.langfuse.create_dataset_item(
                dataset_name=name,
                input=item["input"],
                expected_output=item.get("expected_output"),
                metadata=item.get("metadata", {})
            )

        return dataset

    def run_evaluation(self, dataset_name: str, evaluation_fn, run_name: str = None):
        """Run evaluation on a dataset"""
        if not run_name:
            run_name = f"eval-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        # Get dataset
        dataset = self.langfuse.get_dataset(dataset_name)

        results = []

        for item in dataset.items:
            # Use item.run() context manager for SDK v3
            with item.run(
                run_name=run_name,
                run_metadata={
                    "dataset": dataset_name,
                    "item_id": item.id
                },
                run_description=f"Evaluation run for {dataset_name}"
            ) as root_span:
                # Set tags on the trace
                root_span.update_trace(
                    tags=["evaluation", dataset_name]
                )

                # Get trace ID for results
                trace_id = root_span.trace_id

                # Run evaluation function
                try:
                    output, scores = evaluation_fn(item.input, root_span)

                    # Update span with output
                    root_span.update(
                        output=output,
                        metadata={"expected": item.expected_output}
                    )

                    # Add scores to trace
                    for score_name, score_value in scores.items():
                        root_span.score_trace(
                            name=score_name,
                            value=score_value,
                            data_type="NUMERIC" if isinstance(score_value, (int, float)) else "CATEGORICAL"
                        )

                    # Calculate accuracy if expected output exists
                    if item.expected_output:
                        accuracy = self._calculate_accuracy(output, item.expected_output)
                        root_span.score_trace(name="accuracy", value=accuracy)
                        scores["accuracy"] = accuracy

                    results.append({
                        "item_id": item.id,
                        "input": item.input,
                        "output": output,
                        "expected": item.expected_output,
                        "scores": scores,
                        "trace_id": trace_id
                    })

                except Exception as e:
                    root_span.update(
                        level="ERROR",
                        metadata={"error": str(e)}
                    )
                    results.append({
                        "item_id": item.id,
                        "error": str(e),
                        "trace_id": trace_id
                    })

        # Create dataset run is handled automatically by item.run()
        # Return a mock dataset run object for compatibility
        class DatasetRun:
            def __init__(self, name):
                self.name = name

        dataset_run = DatasetRun(run_name)

        return results, dataset_run

    def llm_as_judge(self, output: str, criteria: Dict[str, str], span):
        """Use LLM to evaluate output based on criteria"""
        with span.start_as_current_span(
            name="llm-judge",
            metadata={"criteria": list(criteria.keys())}
        ) as judge_span:
            # Create evaluation prompt
            criteria_text = "\n".join([f"- {name}: {desc}" for name, desc in criteria.items()])

            judge_prompt = f"""You are an expert evaluator. Please evaluate the following output based on these criteria:

{criteria_text}

Output to evaluate:
{output}

For each criterion, provide a score from 0 to 1 and a brief explanation.
Format your response as JSON with the structure:
{{
    "criterion_name": {{"score": 0.x, "explanation": "..."}},
    ...
}}"""

            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are an evaluation expert. Provide objective, detailed assessments."},
                    {"role": "user", "content": judge_prompt}
                ],
                temperature=0.2,
                response_format={"type": "json_object"}
            )

            judge_output = response.choices[0].message.content
            judge_span.update(output=judge_output)

            try:
                evaluations = json.loads(judge_output)

                # Add scores to trace
                scores = {}
                for criterion, evaluation in evaluations.items():
                    score_value = evaluation.get("score", 0)
                    explanation = evaluation.get("explanation", "")

                    span.score_trace(
                        name=f"judge_{criterion}",
                        value=score_value,
                        comment=explanation
                    )
                    scores[f"judge_{criterion}"] = score_value

                return scores

            except json.JSONDecodeError:
                judge_span.update(
                    level="ERROR",
                    metadata={"raw_output": judge_output}
                )
                return {}

    def _calculate_accuracy(self, output: str, expected: str) -> float:
        """Simple accuracy calculation"""
        # Normalize strings for comparison
        output_normalized = output.lower().strip()
        expected_normalized = expected.lower().strip()

        # Exact match
        if output_normalized == expected_normalized:
            return 1.0

        # Partial match based on keywords
        expected_words = set(expected_normalized.split())
        output_words = set(output_normalized.split())

        if not expected_words:
            return 0.0

        overlap = len(expected_words & output_words)
        return overlap / len(expected_words)


# Example evaluation functions
def sentiment_classifier(input_text: str, span) -> tuple[str, Dict[str, float]]:
    """Example: Sentiment classification evaluation"""
    with span.start_as_current_generation(
        name="sentiment-classification",
        model="gpt-3.5-turbo",
        input=input_text
    ) as generation:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Classify the sentiment as: positive, negative, or neutral"},
                {"role": "user", "content": input_text}
            ],
            temperature=0,
            max_tokens=10
        )

        output = response.choices[0].message.content.strip().lower()
        generation.update(output=output)

        # Confidence score based on response
        confidence = 0.9 if output in ["positive", "negative", "neutral"] else 0.3

        return output, {"confidence": confidence}


def qa_system(input_data: Dict[str, str], span) -> tuple[str, Dict[str, float]]:
    """Example: Question-answering evaluation"""
    context = input_data.get("context", "")
    question = input_data.get("question", "")

    with span.start_as_current_generation(
        name="qa-generation",
        model="gpt-3.5-turbo",
        input={"context": context, "question": question}
    ) as generation:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Answer the question based only on the provided context."},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"}
            ],
            temperature=0.3,
            max_tokens=100
        )

        answer = response.choices[0].message.content
        generation.update(output=answer)

    # Use LLM judge for quality assessment
    eval_framework = EvaluationFramework()
    judge_scores = eval_framework.llm_as_judge(
        answer,
        {
            "relevance": "Does the answer directly address the question?",
            "accuracy": "Is the answer factually correct based on the context?",
            "completeness": "Does the answer fully address all aspects of the question?"
        },
        span
    )

    return answer, judge_scores


if __name__ == "__main__":
    evaluator = EvaluationFramework()

    print("📊 Evaluation Framework Demo")
    print("-" * 50)

    # Example 1: Create and evaluate a sentiment dataset
    print("\n1. Sentiment Analysis Evaluation:")

    sentiment_data = [
        {"input": "I absolutely love this product! Best purchase ever!", "expected_output": "positive"},
        {"input": "This is terrible. Complete waste of money.", "expected_output": "negative"},
        {"input": "It's okay, nothing special but does the job.", "expected_output": "neutral"},
        {"input": "Amazing quality and fast shipping!", "expected_output": "positive"}
    ]

    # Create dataset
    dataset = evaluator.create_dataset(
        name="sentiment-analysis-demo",
        description="Demo dataset for sentiment classification",
        items=sentiment_data
    )
    print(f"Created dataset: {dataset.name}")

    # Run evaluation
    results, run = evaluator.run_evaluation(
        dataset_name="sentiment-analysis-demo",
        evaluation_fn=sentiment_classifier,
        run_name="sentiment-eval-demo"
    )

    # Calculate average accuracy
    accuracies = [r["scores"].get("accuracy", 0) for r in results if "scores" in r]
    avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0

    print("Evaluation complete!")
    print(f"Average accuracy: {avg_accuracy:.2%}")
    print(f"View run at: {settings.langfuse_host}/datasets/{dataset.name}/runs/{run.name}")

    # Example 2: QA System with LLM Judge
    print("\n\n2. Question-Answering with LLM Judge:")
    print("-" * 30)

    qa_data = [
        {
            "input": {
                "context": "Langfuse is an open-source LLM engineering platform that helps teams debug, analyze, and iterate on their LLM applications.",
                "question": "What is Langfuse?"
            },
            "expected_output": "Langfuse is an open-source LLM engineering platform"
        }
    ]

    # Create QA dataset
    qa_dataset = evaluator.create_dataset(
        name="qa-system-demo",
        description="Demo dataset for QA evaluation with LLM judge",
        items=qa_data
    )

    # Run evaluation with LLM judge
    qa_results, qa_run = evaluator.run_evaluation(
        dataset_name="qa-system-demo",
        evaluation_fn=qa_system,
        run_name="qa-eval-with-judge"
    )

    if qa_results and "scores" in qa_results[0]:
        print("LLM Judge Scores:")
        for score_name, score_value in qa_results[0]["scores"].items():
            if score_name.startswith("judge_"):
                print(f"  {score_name[6:]}: {score_value:.2f}")

    print(f"\nView evaluation at: {settings.langfuse_host}/datasets/{qa_dataset.name}/runs/{qa_run.name}")
