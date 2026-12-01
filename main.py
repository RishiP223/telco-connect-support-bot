import os
import sys

# Ensure project root is in the path
project_dir = os.path.dirname(os.path.abspath(__file__))
if project_dir not in sys.path:
    sys.path.append(project_dir)

from rag.retriever import Retriever
from llm.chatbot import Chatbot
from audio.recorder import record_audio
from stt.transcriber import Transcriber
from tts.speaker import generate_speech, play_audio

# Paths for temporary audio files
TEMP_RECORDING = os.path.join(project_dir, 'temp.wav')
TEMP_RESPONSE = os.path.join(project_dir, 'response.mp3')

SORRY_MESSAGE = "I'm sorry, I couldn't understand that. Could you please repeat?"

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_banner():
    print("=" * 64)
    print("   TELCO CONNECT - Voice Customer Support Bot (Milestone 2)   ")
    print("=" * 64)
    print()
    print("  Press Enter to start speaking your question.")
    print("  Type 'exit' to quit.")
    print("  Type 'text' to switch to text-only mode.")
    print("  Type 'voice' to switch back to voice mode.")
    print()
    print("=" * 64)

def main():
    # Force stdout/stderr to UTF-8 on Windows
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')

    index_path = os.path.join(project_dir, 'indexes', 'faiss.index')
    chunks_path = os.path.join(project_dir, 'indexes', 'chunks.pkl')

    # Automatically trigger ingestion if indexes do not exist
    if not os.path.exists(index_path) or not os.path.exists(chunks_path):
        print("RAG Index files not found. Triggering ingestion first...\n")
        from rag.ingest import main as run_ingest
        run_ingest()
        print("\nIngestion completed.\n")

    # ---- Initialize all components ----
    print("Initializing components (this may take a moment on first run)...\n")
    try:
        retriever = Retriever()
        chatbot = Chatbot()
        transcriber = Transcriber()
    except Exception as e:
        print(f"Error initializing components: {e}")
        return

    # Initialize pygame mixer for audio playback
    import pygame
    pygame.mixer.init()

    chat_history = []
    voice_mode = True  # Start in voice mode by default

    clear_screen()
    print_banner()

    while True:
        try:
            if voice_mode:
                user_input = input("\nPress Enter to speak (or type a command): ").strip()
            else:
                user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        # Handle commands
        if user_input.lower() in ['exit', 'quit', 'bye']:
            farewell = "Thank you for contacting Telco Connect. Have a great day!"
            print(f"\nAssistant: {farewell}")
            generate_speech(farewell, TEMP_RESPONSE)
            play_audio(TEMP_RESPONSE)
            break

        if user_input.lower() == 'text':
            voice_mode = False
            print("[Switched to text-only mode]")
            continue

        if user_input.lower() == 'voice':
            voice_mode = True
            print("[Switched to voice mode]")
            continue

        # ---- Get user query (voice or text) ----
        if voice_mode and user_input == '':
            # Empty Enter press -> record audio
            record_audio(TEMP_RECORDING, duration=10)

            print("\n[Transcribing your speech...]")
            user_query = transcriber.transcribe(TEMP_RECORDING)

            if not user_query:
                print(f"\nAssistant: {SORRY_MESSAGE}")
                generate_speech(SORRY_MESSAGE, TEMP_RESPONSE)
                play_audio(TEMP_RESPONSE)
                continue

            print(f"\nYou said: \"{user_query}\"")
        elif not voice_mode and user_input:
            # Text mode with typed input
            user_query = user_input
        else:
            # Voice mode but user typed something other than a command
            # Treat it as a text query for convenience
            user_query = user_input
            if not user_query:
                continue

        # ---- 1. Retrieve context ----
        print("\n[Searching knowledge base...]")
        retrieved_docs = retriever.retrieve(user_query, k=3)

        # Display retrieved chunks for demo visibility
        print("-" * 50)
        for idx, doc in enumerate(retrieved_docs):
            score_str = f"{doc['score']:.4f}"
            snippet = doc['text'][:100].replace('\n', ' ')
            print(f"  {idx + 1}. [Score: {score_str}] {snippet}...")
        print("-" * 50)

        # ---- 2. Generate LLM response ----
        print("[Generating response...]")
        response = chatbot.generate_response(user_query, retrieved_docs, chat_history)
        print(f"\nAssistant: {response}")

        # ---- 3. Speak the response ----
        print("[Speaking response...]")
        if generate_speech(response, TEMP_RESPONSE):
            play_audio(TEMP_RESPONSE)
        else:
            print("[TTS failed, response shown as text above]")

        # ---- 4. Update chat history (keep last 5 turns) ----
        chat_history.append({"role": "user", "content": user_query})
        chat_history.append({"role": "assistant", "content": response})
        if len(chat_history) > 10:
            chat_history = chat_history[-10:]

if __name__ == '__main__':
    main()
