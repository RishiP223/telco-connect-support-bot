"""
Telco Connect — Admin Dashboard

A Flask web application that displays:
  - Live conversation feed with sentiment badges
  - Sentiment distribution chart (Chart.js)
  - Recent negative interactions for escalation review
  - Summary statistics

Usage:
    python dashboard/app.py
    Then open http://localhost:5000
"""

import os
import sys

# Ensure project root is in the path
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_dir not in sys.path:
    sys.path.append(project_dir)

from flask import Flask, render_template, jsonify
from db.database import get_all_conversations, get_sentiment_summary, get_recent_negative

app = Flask(__name__)


@app.route("/")
def index():
    """Serve the main dashboard page."""
    return render_template("index.html")


@app.route("/api/conversations")
def api_conversations():
    """JSON endpoint: all conversations, most recent first."""
    conversations = get_all_conversations(limit=200)
    return jsonify(conversations)


@app.route("/api/sentiment-summary")
def api_sentiment_summary():
    """JSON endpoint: sentiment distribution counts and percentages."""
    summary = get_sentiment_summary()
    return jsonify(summary)


@app.route("/api/negative")
def api_negative():
    """JSON endpoint: recent negative-sentiment conversations."""
    negative = get_recent_negative(limit=20)
    return jsonify(negative)


if __name__ == "__main__":
    print("=" * 60)
    print("  TELCO CONNECT — Admin Dashboard")
    print("  Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)
