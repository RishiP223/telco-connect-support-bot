"""
Conversation logging module using SQLite.

Stores every interaction (user message, bot response, sentiment) in a local
SQLite database for the admin dashboard.
"""

import os
import sqlite3
from datetime import datetime

# Database file path
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "conversations.db")


def _get_connection() -> sqlite3.Connection:
    """Get a database connection, creating the DB and table if needed."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Access columns by name
    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            user_name TEXT DEFAULT '',
            user_message TEXT NOT NULL,
            bot_response TEXT NOT NULL,
            sentiment TEXT DEFAULT 'neutral',
            sentiment_score REAL DEFAULT 0.5,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    return conn


def log_conversation(
    user_id: str,
    user_name: str,
    user_message: str,
    bot_response: str,
    sentiment: str = "neutral",
    sentiment_score: float = 0.5,
) -> int:
    """
    Log a single conversation turn to the database.
    
    Args:
        user_id: Telegram user ID or "terminal"
        user_name: Display name of the user
        user_message: What the user said
        bot_response: What the bot replied
        sentiment: "positive", "negative", or "neutral"
        sentiment_score: Confidence score (0.0 to 1.0)
    
    Returns:
        The row ID of the inserted record.
    """
    conn = _get_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO conversations 
            (user_id, user_name, user_message, bot_response, sentiment, sentiment_score, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, user_name, user_message, bot_response, sentiment, sentiment_score, 
             datetime.now().isoformat()),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_all_conversations(limit: int = 100) -> list:
    """
    Retrieve all conversations, most recent first.
    
    Returns:
        List of dicts with keys: id, user_id, user_name, user_message,
        bot_response, sentiment, sentiment_score, timestamp
    """
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM conversations ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_conversations_by_user(user_id: str, limit: int = 50) -> list:
    """Retrieve conversations for a specific user."""
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM conversations WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_sentiment_summary() -> dict:
    """
    Get a summary of sentiment distribution.
    
    Returns:
        dict with keys: total, positive, negative, neutral (counts),
        and positive_pct, negative_pct, neutral_pct (percentages)
    """
    conn = _get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        if total == 0:
            return {
                "total": 0, "positive": 0, "negative": 0, "neutral": 0,
                "positive_pct": 0, "negative_pct": 0, "neutral_pct": 0,
            }

        positive = conn.execute(
            "SELECT COUNT(*) FROM conversations WHERE sentiment = 'positive'"
        ).fetchone()[0]
        negative = conn.execute(
            "SELECT COUNT(*) FROM conversations WHERE sentiment = 'negative'"
        ).fetchone()[0]
        neutral = total - positive - negative

        return {
            "total": total,
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "positive_pct": round(positive / total * 100, 1),
            "negative_pct": round(negative / total * 100, 1),
            "neutral_pct": round(neutral / total * 100, 1),
        }
    finally:
        conn.close()


def get_recent_negative(limit: int = 10) -> list:
    """Get the most recent negative-sentiment conversations for escalation review."""
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM conversations WHERE sentiment = 'negative' ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


if __name__ == "__main__":
    # Self-test
    print(f"Database path: {DB_PATH}")
    
    # Insert test data
    row_id = log_conversation(
        user_id="test_user_1",
        user_name="Test User",
        user_message="My internet is not working!",
        bot_response="I'm sorry to hear that. Let me help you troubleshoot.",
        sentiment="negative",
        sentiment_score=0.92,
    )
    print(f"Inserted test record with ID: {row_id}")
    
    row_id = log_conversation(
        user_id="test_user_1",
        user_name="Test User",
        user_message="Thanks, it's fixed now!",
        bot_response="Glad to hear that! Is there anything else I can help with?",
        sentiment="positive",
        sentiment_score=0.95,
    )
    print(f"Inserted test record with ID: {row_id}")
    
    # Query
    summary = get_sentiment_summary()
    print(f"\nSentiment Summary: {summary}")
    
    convos = get_all_conversations(limit=5)
    print(f"\nRecent conversations ({len(convos)}):")
    for c in convos:
        label = c["sentiment"].upper()
        print(f"  [{label}] [{c['timestamp']}] {c['user_name']}: {c['user_message'][:60]}...")
    
    print("\nDatabase self-test passed ✅")
