"""
RAG (Retrieval-Augmented Generation) Pipeline with Langfuse

This example demonstrates how to trace a complete RAG pipeline including:
- Document retrieval
- Context building
- Answer generation
- Source attribution
"""

import os
import sys
from datetime import datetime
from typing import Any, Dict, List

from langfuse import Langfuse
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings

# Initialize clients
langfuse = Langfuse(
    public_key=settings.langfuse_public_key,
    secret_key=settings.langfuse_secret_key,
    host=settings.langfuse_host
)

client = OpenAI(api_key=settings.openai_api_key)


class RAGPipeline:
    def __init__(self):
        self.client = client
        # Simulated document store
        self.documents = [
            {
                "id": "doc1",
                "title": "Introduction to Langfuse",
                "content": "Langfuse is an open-source LLM engineering platform that provides observability, evaluation, and prompt management for LLM applications.",
                "metadata": {"category": "overview", "date": "2024-01-15"}
            },
            {
                "id": "doc2",
                "title": "Langfuse Tracing",
                "content": "Tracing in Langfuse allows you to track every step of your LLM pipeline, including API calls, prompts, and custom processing steps.",
                "metadata": {"category": "features", "date": "2024-01-20"}
            },
            {
                "id": "doc3",
                "title": "Evaluation with Langfuse",
                "content": "Langfuse provides comprehensive evaluation capabilities including custom scoring, LLM-as-judge, and dataset-based testing.",
                "metadata": {"category": "features", "date": "2024-01-25"}
            }
        ]

    def search_documents(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Simulate document retrieval with embeddings"""
        # In production, you'd use real embeddings
        # For demo, we'll use simple keyword matching
        scores = []
        query_lower = query.lower()

        for doc in self.documents:
            score = sum(
                1 for word in query_lower.split()
                if word in doc["content"].lower() or word in doc["title"].lower()
            )
            scores.append((score, doc))

        # Sort by relevance score
        scores.sort(key=lambda x: x[0], reverse=True)

        return [doc for _, doc in scores[:top_k]]

    def answer_question(self, question: str, session_id: str = None) -> Dict[str, Any]:
        """Complete RAG pipeline with full tracing"""
        # Create main trace
        trace = langfuse.trace(
            name="rag-pipeline",
            session_id=session_id,
            tags=["rag", "qa", "demo"],
            metadata={
                "question_length": len(question),
                "timestamp": datetime.now().isoformat()
            }
        )

        try:
            # Step 1: Retrieve relevant documents
            retrieval_span = trace.span(
                name="document-retrieval",
                metadata={"retrieval_method": "keyword_similarity"}
            )

            relevant_docs = self.search_documents(question, top_k=3)

            retrieval_span.end(
                output=f"Retrieved {len(relevant_docs)} documents",
                metadata={
                    "doc_ids": [doc["id"] for doc in relevant_docs],
                    "doc_count": len(relevant_docs)
                }
            )

            # Step 2: Build context
            context_span = trace.span(name="context-building")

            context = "\n\n".join([
                f"[{doc['title']}]\n{doc['content']}"
                for doc in relevant_docs
            ])

            context_span.end(
                output=f"Built context with {len(context)} characters",
                metadata={"context_length": len(context)}
            )

            # Step 3: Generate answer
            generation = trace.generation(
                name="answer-generation",
                model="gpt-3.5-turbo",
                input={
                    "question": question,
                    "context": context
                },
                metadata={"doc_count": len(relevant_docs)}
            )

            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Answer questions based on the provided context. If the answer is not in the context, say so."
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer based on the context provided:"
                }
            ]

            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                temperature=0.3,
                max_tokens=200
            )

            answer = response.choices[0].message.content

            generation.end(
                output=answer,
                usage={
                    "total_tokens": response.usage.total_tokens if response.usage else 0,
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                    "completion_tokens": response.usage.completion_tokens if response.usage else 0
                }
            )

            # Step 4: Score answer quality
            self._score_answer(trace, question, answer, relevant_docs)

            # Return complete result
            result = {
                "question": question,
                "answer": answer,
                "sources": [
                    {
                        "title": doc["title"],
                        "id": doc["id"],
                        "category": doc["metadata"]["category"]
                    }
                    for doc in relevant_docs
                ],
                "trace_id": trace.id,
                "trace_url": f"{settings.langfuse_host}/trace/{trace.id}"
            }

            return result

        except Exception as e:
            trace.event(
                name="pipeline-error",
                level="ERROR",
                metadata={"error": str(e)}
            )
            raise

    def _score_answer(self, trace, question: str, answer: str, sources: List[Dict]):
        """Score the answer quality"""
        # Relevance score (simple length-based)
        relevance = min(len(answer) / 200, 1.0)
        trace.score(
            name="answer_relevance",
            value=relevance,
            comment="Based on answer length and completeness"
        )

        # Source usage score
        source_usage = sum(
            1 for doc in sources
            if any(word in answer.lower() for word in doc["title"].lower().split())
        ) / len(sources) if sources else 0

        trace.score(
            name="source_usage",
            value=source_usage,
            comment=f"Used {int(source_usage * len(sources))}/{len(sources)} sources"
        )

        # Confidence score (based on definitive language)
        confidence_indicators = ["definitely", "clearly", "certainly", "according to", "based on"]
        confidence = sum(
            1 for indicator in confidence_indicators
            if indicator in answer.lower()
        ) / len(confidence_indicators)

        trace.score(
            name="answer_confidence",
            value=confidence,
            comment="Based on definitive language usage"
        )


def main():
    """Run RAG pipeline demo"""
    print("🔍 RAG Pipeline Demo with Langfuse")
    print("-" * 50)

    rag = RAGPipeline()

    # Example questions
    questions = [
        "What is Langfuse?",
        "How does tracing work in Langfuse?",
        "What evaluation features does Langfuse provide?",
        "Can Langfuse help with debugging LLM applications?"
    ]

    session_id = f"rag-demo-{int(datetime.now().timestamp())}"

    for i, question in enumerate(questions, 1):
        print(f"\n{i}. Question: {question}")

        result = rag.answer_question(question, session_id=session_id)

        print(f"   Answer: {result['answer']}")
        print(f"   Sources: {', '.join([s['title'] for s in result['sources']])}")
        print(f"   Trace: {result['trace_url']}")

    print(f"\n✅ View complete session at: {settings.langfuse_host}/sessions/{session_id}")


if __name__ == "__main__":
    main()
