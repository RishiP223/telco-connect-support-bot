import os
import sys

# Ensure project root is in path
project_dir = os.path.dirname(os.path.abspath(__file__))
if project_dir not in sys.path:
    sys.path.append(project_dir)

from rag.retriever import Retriever
from llm.chatbot import Chatbot

def run_test_case(retriever, chatbot, label, query):
    print("\n" + "="*80)
    print(f"TEST CASE: {label}")
    print(f"Query: '{query}'")
    print("="*80)

    # 1. Retrieve chunks
    docs = retriever.retrieve(query, k=2)
    print("Retrieved Chunks:")
    for idx, doc in enumerate(docs):
        print(f"  {idx + 1}. [Score: {doc['score']:.4f}] {doc['text'][:140]}...")

    # 2. Get LLM response
    print("\nAssistant Response:")
    response = chatbot.generate_response(query, docs, [])
    print(response)
    print("="*80)
    return response

def main():
    # Force stdout and stderr to use UTF-8 encoding to avoid Windows console errors
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')

    try:
        retriever = Retriever()
        chatbot = Chatbot()
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    # Test cases for English-only customer support bot
    test_cases = [
        ("Billing and Autopay", "What is the policy for billing cycles and automatic payments?"),
        ("eSIM Activation", "How can I convert my physical SIM card to an eSIM?"),
        ("Slow Internet Troubleshooting", "My mobile data is running extremely slow, what should I do?"),
        ("Irrelevant Query (Grounding Check)", "What is the capital of France?")
    ]

    for label, query in test_cases:
        run_test_case(retriever, chatbot, label, query)

if __name__ == '__main__':
    main()
