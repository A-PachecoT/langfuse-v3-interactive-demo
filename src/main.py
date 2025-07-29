#!/usr/bin/env python3
"""
Langfuse Demo - Main Entry Point

This demo showcases the key features of Langfuse:
1. Basic observability and tracing
2. Prompt management and A/B testing
3. Evaluation framework with datasets
4. Advanced features (agents, parallel processing, custom metrics)
"""

import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

# Load environment variables
load_dotenv()

# Check for required environment variables
required_vars = ["OPENAI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"]
missing_vars = [var for var in required_vars if not os.getenv(var)]

if missing_vars:
    console = Console()
    console.print(f"[red]Missing required environment variables: {', '.join(missing_vars)}[/red]")
    console.print("\n[yellow]Please copy .env.example to .env and fill in your API keys:[/yellow]")
    console.print("cp .env.example .env")
    sys.exit(1)

# Import demo modules
from advanced_features import AdvancedFeatures
from basic_chat import ChatApplication
from config import settings
from evaluation import EvaluationFramework, sentiment_classifier
from prompt_management import PromptManager

console = Console()


def show_menu():
    """Display the main menu"""
    table = Table(title="Langfuse Demo Menu", show_header=True, header_style="bold magenta")
    table.add_column("Option", style="cyan", width=12)
    table.add_column("Feature", style="green")
    table.add_column("Description", style="white")

    table.add_row("1", "Basic Chat", "Demonstrate basic observability with chat completions")
    table.add_row("2", "Text Summarization", "Show custom scoring and metrics")
    table.add_row("3", "Prompt Management", "A/B test prompts and use managed prompts")
    table.add_row("4", "Evaluation", "Run evaluations on datasets with LLM judge")
    table.add_row("5", "Multi-step Agent", "Complex agent with multiple traced steps")
    table.add_row("6", "Parallel Processing", "Process multiple queries in parallel")
    table.add_row("7", "Session Tracking", "Track user sessions across interactions")
    table.add_row("8", "Run All Demos", "Execute all demonstrations")
    table.add_row("0", "Exit", "Exit the demo")

    console.print(table)


def demo_basic_chat():
    """Run basic chat demo"""
    console.print(Panel.fit("🤖 Basic Chat Demo", style="bold blue"))

    chat_app = ChatApplication()

    # Interactive chat
    console.print("\n[yellow]Starting interactive chat. Type 'exit' to quit.[/yellow]")
    session_id = f"demo-session-{os.getpid()}"

    while True:
        user_input = Prompt.ask("\n[cyan]You[/cyan]")

        if user_input.lower() in ['exit', 'quit']:
            break

        response = chat_app.chat(user_input, session_id=session_id, user_id="demo-user")
        console.print(f"\n[green]Assistant[/green]: {response}")

    console.print(f"\n[dim]View session at: {settings.langfuse_host}/sessions/{session_id}[/dim]")


def demo_summarization():
    """Run text summarization demo"""
    console.print(Panel.fit("📝 Text Summarization Demo", style="bold blue"))

    chat_app = ChatApplication()

    sample_text = """
    Langfuse is revolutionizing the way developers work with Large Language Models (LLMs). 
    As an open-source LLM engineering platform, it provides comprehensive observability, 
    evaluation, and prompt management capabilities. Teams can track every LLM interaction, 
    monitor costs and latency, evaluate model outputs with custom metrics, and manage 
    prompts with version control. The platform integrates seamlessly with popular frameworks 
    and supports all major LLM providers. With features like session tracking, user analytics, 
    and A/B testing for prompts, Langfuse enables data-driven optimization of LLM applications. 
    Whether you're building chatbots, content generators, or complex AI agents, Langfuse 
    provides the tools needed to debug, analyze, and improve your LLM-powered applications.
    """

    console.print("\n[yellow]Original text:[/yellow]")
    console.print(sample_text)

    console.print("\n[yellow]Generating summary...[/yellow]")
    summary, trace_id = chat_app.summarize_text(sample_text)

    console.print(f"\n[green]Summary:[/green] {summary}")
    console.print(f"\n[dim]View trace with scores at: {settings.langfuse_host}/trace/{trace_id}[/dim]")


def demo_prompt_management():
    """Run prompt management demo"""
    console.print(Panel.fit("🎯 Prompt Management Demo", style="bold blue"))

    pm = PromptManager()

    # A/B Testing
    console.print("\n[yellow]Running A/B test on customer support prompts...[/yellow]")

    prompt_a = "You are a technical support agent. Be precise and technical in your responses."
    prompt_b = "You are a friendly support agent. Use simple language and be empathetic."

    test_cases = [
        {
            "input": "My internet is really slow today",
            "expected_keywords": ["speed", "connection", "router", "bandwidth"]
        },
        {
            "input": "I can't log into my account",
            "expected_keywords": ["password", "reset", "email", "username"]
        }
    ]

    results = pm.ab_test_prompts(prompt_a, prompt_b, test_cases)

    # Display results
    table = Table(title="A/B Test Results")
    table.add_column("Prompt", style="cyan")
    table.add_column("Average Score", style="green")

    table.add_row("Prompt A (Technical)", f"{results['prompt_a']['average_score']:.2f}")
    table.add_row("Prompt B (Friendly)", f"{results['prompt_b']['average_score']:.2f}")

    console.print(table)
    console.print(f"\n[green]Winner: Prompt {results['winner']}[/green]")
    console.print(f"\n[dim]View detailed results at: {settings.langfuse_host}/trace/{results['trace_id']}[/dim]")


def demo_evaluation():
    """Run evaluation framework demo"""
    console.print(Panel.fit("📊 Evaluation Framework Demo", style="bold blue"))

    evaluator = EvaluationFramework()

    # Create sentiment analysis dataset
    console.print("\n[yellow]Creating sentiment analysis dataset...[/yellow]")

    sentiment_data = [
        {"input": "This product exceeded all my expectations!", "expected_output": "positive"},
        {"input": "Terrible experience, would not recommend.", "expected_output": "negative"},
        {"input": "It's fine, nothing special.", "expected_output": "neutral"},
    ]

    dataset = evaluator.create_dataset(
        name="demo-sentiment-dataset",
        description="Demo dataset for sentiment analysis",
        items=sentiment_data
    )

    console.print(f"[green]Created dataset: {dataset.name}[/green]")

    # Run evaluation
    console.print("\n[yellow]Running evaluation...[/yellow]")

    results, run = evaluator.run_evaluation(
        dataset_name="demo-sentiment-dataset",
        evaluation_fn=sentiment_classifier,
        run_name="demo-eval-run"
    )

    # Display results
    accuracies = [r["scores"].get("accuracy", 0) for r in results if "scores" in r]
    avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0

    console.print("\n[green]Evaluation Results:[/green]")
    console.print(f"Items evaluated: {len(results)}")
    console.print(f"Average accuracy: {avg_accuracy:.2%}")
    console.print(f"\n[dim]View run at: {settings.langfuse_host}/datasets/{dataset.name}/runs/{run.name}[/dim]")


def demo_multi_step_agent():
    """Run multi-step agent demo"""
    console.print(Panel.fit("🚀 Multi-Step Agent Demo", style="bold blue"))

    features = AdvancedFeatures()

    task = "Plan a weekend trip to Paris for a couple interested in art and food"

    console.print(f"\n[yellow]Task:[/yellow] {task}")
    console.print("\n[yellow]Agent is working...[/yellow]")

    result = features.multi_step_agent(task, session_id="demo-agent-session")

    console.print(f"\n[green]Agent Output:[/green]\n{result}")
    console.print(f"\n[dim]View trace at: {settings.langfuse_host}/sessions/demo-agent-session[/dim]")


def demo_parallel_processing():
    """Run parallel processing demo"""
    console.print(Panel.fit("⚡ Parallel Processing Demo", style="bold blue"))

    features = AdvancedFeatures()

    queries = [
        "What is machine learning?",
        "Explain blockchain in simple terms",
        "What are microservices?",
        "Define edge computing"
    ]

    console.print("\n[yellow]Processing queries in parallel...[/yellow]")
    for q in queries:
        console.print(f"  • {q}")

    results, trace_id = features.parallel_processing_demo(queries)

    # Display results
    table = Table(title="Parallel Processing Results")
    table.add_column("Query", style="cyan", width=40)
    table.add_column("Time (s)", style="green")

    for r in results:
        table.add_row(r["query"][:40] + "...", f"{r['time']:.2f}")

    console.print(table)
    console.print(f"\n[dim]View trace at: {settings.langfuse_host}/trace/{trace_id}[/dim]")


def demo_session_tracking():
    """Run session tracking demo"""
    console.print(Panel.fit("👥 Session Tracking Demo", style="bold blue"))

    features = AdvancedFeatures()

    messages = [
        "Hi, I'm learning about Langfuse",
        "What are the main features?",
        "How does evaluation work?",
        "Thanks for the help!"
    ]

    console.print("\n[yellow]Simulating user session...[/yellow]")

    result = features.session_tracking_demo(
        user_id="demo-user-123",
        messages=messages
    )

    console.print("\n[green]Session Summary:[/green]")
    console.print(f"Session ID: {result['session_id']}")
    console.print(f"User ID: {result['user_id']}")
    console.print(f"Interactions: {len(result['interactions'])}")

    console.print("\n[yellow]Conversation:[/yellow]")
    for interaction in result['interactions']:
        console.print(f"\n[cyan]User:[/cyan] {interaction['message']}")
        console.print(f"[green]Assistant:[/green] {interaction['response'][:100]}...")

    console.print(f"\n[dim]View session at: {result['session_url']}[/dim]")


def run_all_demos():
    """Run all demonstrations"""
    demos = [
        ("Text Summarization", demo_summarization),
        ("Prompt Management", demo_prompt_management),
        ("Evaluation Framework", demo_evaluation),
        ("Multi-Step Agent", demo_multi_step_agent),
        ("Parallel Processing", demo_parallel_processing),
        ("Session Tracking", demo_session_tracking)
    ]

    for name, demo_func in demos:
        console.print(f"\n{'='*60}")
        console.print(f"Running: {name}")
        console.print(f"{'='*60}")

        try:
            demo_func()
        except Exception as e:
            console.print(f"[red]Error in {name}: {str(e)}[/red]")

        if name != demos[-1][0]:  # Don't pause after last demo
            input("\nPress Enter to continue to next demo...")


def main():
    """Main entry point"""
    console.print(Panel.fit(
        "[bold]Welcome to the Langfuse Demo![/bold]\n\n"
        "This demo showcases the key features of Langfuse:\n"
        "• Observability and tracing\n"
        "• Prompt management\n"
        "• Evaluation framework\n"
        "• Advanced features",
        style="bold magenta"
    ))

    console.print(f"\n[dim]Connected to Langfuse at: {settings.langfuse_host}[/dim]")

    while True:
        show_menu()
        choice = Prompt.ask("\n[bold cyan]Select an option[/bold cyan]", choices=["0", "1", "2", "3", "4", "5", "6", "7", "8"])

        if choice == "0":
            console.print("\n[yellow]Thanks for trying the Langfuse demo![/yellow]")
            break
        elif choice == "1":
            demo_basic_chat()
        elif choice == "2":
            demo_summarization()
        elif choice == "3":
            demo_prompt_management()
        elif choice == "4":
            demo_evaluation()
        elif choice == "5":
            demo_multi_step_agent()
        elif choice == "6":
            demo_parallel_processing()
        elif choice == "7":
            demo_session_tracking()
        elif choice == "8":
            run_all_demos()

        if choice != "8":  # Don't pause if running all demos
            input("\nPress Enter to return to menu...")


if __name__ == "__main__":
    main()
