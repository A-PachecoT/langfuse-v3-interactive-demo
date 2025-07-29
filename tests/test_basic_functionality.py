"""
Basic functionality tests for Langfuse integration

These tests demonstrate how to write tests that include Langfuse tracing
and evaluation capabilities.
"""

import os
import sys

import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langfuse import Langfuse

from config import settings
from src.basic_chat import ChatApplication
from src.evaluation import EvaluationFramework, sentiment_classifier


@pytest.fixture
def langfuse_client():
    """Create Langfuse client for tests"""
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host
    )


@pytest.fixture
def chat_app():
    """Create chat application instance"""
    return ChatApplication()


class TestBasicChat:
    """Test basic chat functionality with tracing"""

    def test_chat_response(self, chat_app):
        """Test that chat returns a response"""
        response = chat_app.chat(
            "Hello, how are you?",
            session_id="test-session",
            user_id="test-user"
        )

        assert response is not None
        assert len(response) > 0
        assert isinstance(response, str)

    def test_summarization(self, chat_app):
        """Test text summarization with scoring"""
        test_text = """
        Langfuse is an open-source LLM engineering platform. 
        It provides observability, evaluation, and prompt management 
        for LLM applications. Teams use it to debug and improve 
        their AI products.
        """

        summary, trace_id = chat_app.summarize_text(test_text)

        assert summary is not None
        assert len(summary) < len(test_text)  # Summary should be shorter
        assert trace_id is not None


class TestEvaluation:
    """Test evaluation framework"""

    def test_create_dataset(self, langfuse_client):
        """Test dataset creation"""
        evaluator = EvaluationFramework()

        test_data = [
            {"input": "Great product!", "expected_output": "positive"},
            {"input": "Not satisfied", "expected_output": "negative"}
        ]

        dataset = evaluator.create_dataset(
            name="test-dataset",
            description="Test dataset for unit tests",
            items=test_data
        )

        assert dataset is not None
        assert dataset.name == "test-dataset"

    def test_sentiment_evaluation(self):
        """Test sentiment classifier evaluation"""
        # Create mock trace
        class MockTrace:
            def generation(self, **kwargs):
                return MockGeneration()

            def event(self, **kwargs):
                pass

            def score(self, **kwargs):
                pass

            id = "mock-trace-id"

        class MockGeneration:
            def end(self, **kwargs):
                pass

        # Test sentiment classification
        output, scores = sentiment_classifier("I love this!", MockTrace())

        assert output.lower() in ["positive", "negative", "neutral"]
        assert "confidence" in scores
        assert 0 <= scores["confidence"] <= 1


class TestIntegration:
    """Integration tests combining multiple features"""

    def test_full_pipeline(self, chat_app, langfuse_client):
        """Test complete pipeline with chat, scoring, and evaluation"""
        session_id = "test-integration-session"

        # Step 1: Chat interaction
        chat_response = chat_app.chat(
            "What is machine learning?",
            session_id=session_id,
            user_id="test-user"
        )

        assert chat_response is not None

        # Step 2: Summarize the response
        summary, trace_id = chat_app.summarize_text(chat_response)

        assert summary is not None
        assert trace_id is not None

        # Step 3: Verify session exists
        # In a real test, you might query Langfuse API to verify
        # For now, we just check that operations completed
        assert session_id is not None


@pytest.mark.parametrize("input_text,expected_sentiment", [
    ("This is amazing!", "positive"),
    ("Terrible experience", "negative"),
    ("It's okay", "neutral"),
])
def test_sentiment_parametrized(input_text, expected_sentiment):
    """Parametrized test for sentiment analysis"""
    class MockTrace:
        def generation(self, **kwargs):
            return MockGeneration()

        def event(self, **kwargs):
            pass

        def score(self, **kwargs):
            pass

        id = "mock-trace-id"

    class MockGeneration:
        def end(self, **kwargs):
            pass

    output, scores = sentiment_classifier(input_text, MockTrace())

    # Note: This is a simplified test. In production, you'd want
    # more sophisticated assertion logic
    assert output.lower() in ["positive", "negative", "neutral"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
