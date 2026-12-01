"""
Telegram Bot for Telco Connect Customer Support.

Accepts voice messages and text messages from users.
Processes them through the RAG + LLM pipeline and replies with voice messages.

Usage:
    1. Create a bot via @BotFather on Telegram and get the token.
    2. Set the token in this file or as an environment variable TELEGRAM_BOT_TOKEN.
    3. Run: python telegram_bot.py
"""

import os
import sys
import asyncio
import logging

# Ensure project root is in the path
project_dir = os.path.dirname(os.path.abspath(__file__))
if project_dir not in sys.path:
    sys.path.append(project_dir)

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

from rag.retriever import Retriever
from llm.chatbot import Chatbot
from stt.transcriber import Transcriber
from tts.speaker import generate_speech_async
from utils.audio_converter import ogg_to_wav, mp3_to_ogg
from analysis.sentiment import SentimentAnalyzer
from db.database import log_conversation

# ── Configuration ──────────────────────────────────────────────────────────────

# Replace with your actual token from @BotFather, or set env var TELEGRAM_BOT_TOKEN
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")

# Temp file paths (per-update, cleaned up after each message)
TMP_DIR = os.path.join(project_dir, "tmp")
os.makedirs(TMP_DIR, exist_ok=True)

SORRY_MESSAGE = "I'm sorry, I couldn't understand that. Could you please repeat your question?"

# ── Logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Global Components (initialized once at startup) ───────────────────────────

retriever = None
chatbot = None
transcriber = None
sentiment_analyzer = None

# Per-user chat history: { user_id: [ {role, content}, ... ] }
user_histories = {}

MAX_HISTORY = 10  # Keep last 5 turns (10 messages) per user


# ── Helper Functions ──────────────────────────────────────────────────────────

def get_history(user_id: int) -> list:
    """Get or create chat history for a user."""
    if user_id not in user_histories:
        user_histories[user_id] = []
    return user_histories[user_id]


def update_history(user_id: int, user_msg: str, bot_msg: str):
    """Append a turn to chat history and trim to MAX_HISTORY."""
    history = get_history(user_id)
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": bot_msg})
    if len(history) > MAX_HISTORY:
        user_histories[user_id] = history[-MAX_HISTORY:]


def process_query(user_query: str, user_id: int, user_name: str = "") -> str:
    """
    Run the RAG + LLM pipeline on the user's query.
    Also runs sentiment analysis and logs the conversation.
    Returns the response text.
    """
    history = get_history(user_id)

    # Retrieve relevant FAQ chunks
    retrieved_docs = retriever.retrieve(user_query, k=3)

    # Log retrieved chunks for debugging
    logger.info(f"User {user_id} query: '{user_query}'")
    for i, doc in enumerate(retrieved_docs):
        logger.info(f"  Chunk {i+1} [Score: {doc['score']:.4f}]: {doc['text'][:80]}...")

    # Run sentiment analysis on user's message
    sentiment_result = sentiment_analyzer.analyze(user_query)
    sentiment_label = sentiment_result["label"]
    sentiment_score = sentiment_result["score"]
    logger.info(f"  Sentiment: {sentiment_label} ({sentiment_score:.4f})")

    # Generate LLM response
    response = chatbot.generate_response(user_query, retrieved_docs, history)

    # Update history
    update_history(user_id, user_query, response)

    # Log conversation to database
    try:
        log_conversation(
            user_id=str(user_id),
            user_name=user_name,
            user_message=user_query,
            bot_response=response,
            sentiment=sentiment_label,
            sentiment_score=sentiment_score,
        )
    except Exception as e:
        logger.error(f"Failed to log conversation: {e}")

    return response


async def send_voice_reply(update: Update, text: str, user_id: int):
    """
    Generates TTS from text and sends it as a Telegram voice message.
    Falls back to text-only reply if TTS or conversion fails.
    """
    mp3_path = os.path.join(TMP_DIR, f"response_{user_id}.mp3")
    ogg_path = os.path.join(TMP_DIR, f"response_{user_id}.ogg")

    try:
        # Generate MP3 using edge-tts (async version for Telegram's event loop)
        if not await generate_speech_async(text, mp3_path):
            logger.warning("TTS generation failed, falling back to text reply.")
            await update.message.reply_text(text)
            return

        # Convert MP3 → OGG/Opus for Telegram
        if not mp3_to_ogg(mp3_path, ogg_path):
            logger.warning("MP3 to OGG conversion failed, falling back to text reply.")
            await update.message.reply_text(text)
            return

        # Send voice message
        with open(ogg_path, "rb") as voice_file:
            await update.message.reply_voice(voice=voice_file)

        # Also send the text version for readability
        await update.message.reply_text(f"📝 {text}")

    finally:
        # Clean up temp files
        for path in [mp3_path, ogg_path]:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass


# ── Bot Handlers ──────────────────────────────────────────────────────────────

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /start command."""
    user = update.effective_user
    welcome = (
        f"👋 Hello {user.first_name}! Welcome to Telco Connect Customer Support.\n\n"
        f"🎙️ Send me a **voice message** with your question, or type it out.\n\n"
        f"I can help you with:\n"
        f"  • Billing & Payments\n"
        f"  • Plans & Upgrades\n"
        f"  • Network & Connectivity\n"
        f"  • SIM & eSIM\n"
        f"  • Account Management\n\n"
        f"Type /clear to reset our conversation."
    )
    await update.message.reply_text(welcome, parse_mode="Markdown")


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle the /clear command — reset chat history for this user."""
    user_id = update.effective_user.id
    user_histories[user_id] = []
    await update.message.reply_text("🔄 Conversation history cleared. Ask me a fresh question!")


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle incoming voice messages.
    Pipeline: download .ogg → convert to .wav → STT → RAG + LLM → TTS → reply with voice
    """
    user_id = update.effective_user.id
    ogg_path = os.path.join(TMP_DIR, f"input_{user_id}.ogg")
    wav_path = os.path.join(TMP_DIR, f"input_{user_id}.wav")

    try:
        # Show "typing" indicator
        await update.message.chat.send_action("typing")

        # 1. Download the voice message from Telegram servers
        voice = update.message.voice
        voice_file = await context.bot.get_file(voice.file_id)
        await voice_file.download_to_drive(custom_path=ogg_path)
        logger.info(f"Downloaded voice message from user {user_id} ({voice.duration}s)")

        # 2. Convert OGG → WAV for Whisper
        if not ogg_to_wav(ogg_path, wav_path):
            await update.message.reply_text("❌ Sorry, I had trouble processing your audio. Please try again.")
            return

        # 3. Transcribe with faster-whisper
        await update.message.chat.send_action("typing")
        user_text = transcriber.transcribe(wav_path)

        if not user_text:
            # Empty or unintelligible audio
            await send_voice_reply(update, SORRY_MESSAGE, user_id)
            return

        logger.info(f"Transcribed from user {user_id}: '{user_text}'")

        # Echo back what we heard
        await update.message.reply_text(f"🎤 I heard: \"{user_text}\"")

        # 4. Process through RAG + LLM
        await update.message.chat.send_action("typing")
        user_name = update.effective_user.first_name or ""
        response = process_query(user_text, user_id, user_name)

        # 5. Reply with voice
        await send_voice_reply(update, response, user_id)

    finally:
        # Clean up input temp files
        for path in [ogg_path, wav_path]:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle incoming text messages.
    Pipeline: text → RAG + LLM → TTS → reply with voice + text
    """
    user_id = update.effective_user.id
    user_text = update.message.text.strip()

    if not user_text:
        return

    logger.info(f"Text message from user {user_id}: '{user_text}'")

    # Show typing indicator
    await update.message.chat.send_action("typing")

    # Process through RAG + LLM
    user_name = update.effective_user.first_name or ""
    response = process_query(user_text, user_id, user_name)

    # Reply with voice + text
    await send_voice_reply(update, response, user_id)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global retriever, chatbot, transcriber, sentiment_analyzer

    # Force UTF-8 on Windows
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')

    # Validate token
    if BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        print("=" * 60)
        print("ERROR: Bot token not configured!")
        print()
        print("To get a token:")
        print("  1. Open Telegram and message @BotFather")
        print("  2. Send /newbot and follow the prompts")
        print("  3. Copy the token and either:")
        print("     a. Set env var: set TELEGRAM_BOT_TOKEN=your_token")
        print("     b. Paste it into BOT_TOKEN in telegram_bot.py")
        print("=" * 60)
        return

    # Initialize all AI components
    print("=" * 60)
    print("  TELCO CONNECT — Telegram Voice Support Bot")
    print("=" * 60)
    print()
    print("Initializing components (this may take a moment)...")

    try:
        retriever = Retriever()
        chatbot = Chatbot()
        transcriber = Transcriber()
        sentiment_analyzer = SentimentAnalyzer()
    except Exception as e:
        print(f"Error initializing components: {e}")
        return

    print()
    print("All components ready. Starting Telegram bot...")
    print("Press Ctrl+C to stop.")
    print()

    # Build and run the Telegram bot
    app = Application.builder().token(BOT_TOKEN).build()

    # Register handlers
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("clear", clear_command))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    # Start polling for updates
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
