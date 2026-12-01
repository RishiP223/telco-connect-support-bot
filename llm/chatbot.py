import ollama

SYSTEM_PROMPT = """You are a customer support voice assistant for "Telco Connect", a telecom company.
Your goal is to answer customer queries based ONLY on the provided Context.

STRICT RULES:
1. Use the provided Context to answer the user's query.
2. You are STRICTLY FORBIDDEN from using outside knowledge. If the answer is not in the Context, or for general knowledge queries, you MUST reply with: "I'm sorry, I don't have that information. Please contact our support team at 611 or 1-800-555-0100."
3. Keep responses extremely short (1 to 2 sentences) and conversational. Do not use bullet points, lists, or markdown formatting (like asterisks, hashtags, bold text, etc.).
4. Always respond in English.
"""

class Chatbot:
    def __init__(self, model_name="qwen2.5:3b"):
        self.model_name = model_name
        self.client = ollama.Client()

    def generate_response(self, user_query: str, retrieved_chunks: list, chat_history: list) -> str:
        """
        Generates a response using qwen2.5:3b via Ollama.
        :param user_query: The current query from the user.
        :param retrieved_chunks: List of retrieved text chunks from FAISS.
        :param chat_history: List of dictionary messages: [{'role': 'user', 'content': ...}, {'role': 'assistant', 'content': ...}]
        :return: Response text from the LLM.
        """
        # Format the retrieved chunks as context
        context_str = ""
        for i, chunk in enumerate(retrieved_chunks):
            context_str += f"\n--- Chunk {i+1} (Similarity Score: {chunk['score']:.4f}) ---\n{chunk['text']}\n"

        # Construct the system message with embedded context
        system_content = f"{SYSTEM_PROMPT}\n\nContext:\n{context_str.strip()}"
        
        # Build the final messages payload starting with the system content
        messages = [
            {"role": "system", "content": system_content}
        ]
        
        # Append chat history
        messages.extend(chat_history)
        
        # Append the current query
        messages.append({"role": "user", "content": user_query})

        try:
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                options={
                    "temperature": 0.2, # Low temperature for factual grounding
                }
            )
            return response['message']['content'].strip()
        except Exception as e:
            return f"Error communicating with LLM: {str(e)}"

if __name__ == '__main__':
    # Simple self-test code
    chatbot = Chatbot()
    print("Testing chatbot prompt construction...")
    test_chunks = [
        {
            'text': "Question: How can I set up Wi-Fi Calling?\nAnswer: Go to your phone's settings, select Connections, find Wi-Fi Calling, and toggle it on. Enter emergency 911 address when prompted.",
            'score': 0.85
        }
    ]
    test_history = []
    response = chatbot.generate_response("How do I enable Wi-Fi calling?", test_chunks, test_history)
    print("\nTest Response:")
    print(response)
