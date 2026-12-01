# 📞 Telco Connect — AI Voice Customer Support Bot

An end-to-end **voice-based customer support assistant** for a telecom company, built entirely with free and open-source tools. Customers interact via **Telegram voice messages**, and the bot responds with spoken answers grounded in company knowledge. Includes **sentiment analysis** and a live **admin dashboard**.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🎙️ **Voice In / Voice Out** | Customers send voice messages on Telegram; bot replies with voice |
| 🧠 **RAG-Powered Answers** | Retrieval-Augmented Generation using FAISS + Qwen 2.5 LLM |
| 🔒 **Grounded Responses** | Bot only answers from company FAQ — no hallucinated information |
| 😡 **Sentiment Analysis** | Detects frustrated customers using a local DistilBERT model |
| 📊 **Admin Dashboard** | Real-time web dashboard with sentiment charts and escalation alerts |
| 💬 **Multi-Turn Context** | Remembers conversation history per user (last 5 turns) |
| 🆓 **100% Free** | No paid APIs — everything runs locally |

---

## 🏗️ Architecture

```
                          ┌──────────────────┐
                          │   Telegram User   │
                          │  (Voice / Text)   │
                          └────────┬─────────┘
                                   │
                          ┌────────▼─────────┐
                          │  Telegram Bot API  │
                          │ (python-telegram-  │
                          │       bot)         │
                          └────────┬─────────┘
                                   │
               ┌───────────────────▼───────────────────┐
               │           telegram_bot.py              │
               │         (Main Orchestrator)            │
               └──┬────┬────┬────┬────┬────┬───────────┘
                  │    │    │    │    │    │
        ┌─────┘    │    │    │    │    └──────┐
        ▼          ▼    │    ▼    ▼           ▼
   ┌─────────┐ ┌──────┐│┌───────┐┌────────┐┌──────────┐
   │ FFmpeg   │ │ STT  │││  RAG  ││  LLM   ││Sentiment │
   │ OGG→WAV │ │Whisper│││ FAISS ││Qwen2.5 ││DistilBERT│
   └─────────┘ └──────┘│└───────┘└────────┘└──────────┘
                        │                        │
                   ┌────▼────┐            ┌──────▼──────┐
                   │  TTS    │            │   SQLite    │
                   │edge-tts │            │  Logging    │
                   │ MP3→OGG │            └──────┬──────┘
                   └─────────┘                   │
                                          ┌──────▼──────┐
                                          │  Flask      │
                                          │  Dashboard  │
                                          │ :5000       │
                                          └─────────────┘
```

### Data Flow (Voice Message)

```
User voice (.ogg) → FFmpeg → .wav → Whisper STT → text
                                                    │
                              ┌─────────────────────┤
                              ▼                     ▼
                       Sentiment Analysis    FAISS Retrieval
                       (positive/negative)   (top 3 chunks)
                              │                     │
                              ▼                     ▼
                        SQLite Log          Qwen 2.5 LLM
                                                    │
                                                    ▼
                                            Response text
                                                    │
                                                    ▼
                                    edge-tts → .mp3 → FFmpeg → .ogg
                                                                 │
                                                                 ▼
                                                    Voice reply on Telegram
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM | Qwen 2.5:3b (Ollama) | Grounded response generation |
| Embeddings | all-MiniLM-L6-v2 | Semantic search vectors |
| Vector DB | FAISS | Fast similarity search |
| STT | faster-whisper (small) | Speech to text (CPU, int8) |
| TTS | edge-tts | Text to speech (Microsoft Edge voices) |
| Sentiment | tabularisai/robust-sentiment-analysis | Customer sentiment detection |
| Bot Platform | Telegram Bot API | Customer-facing voice interface |
| Audio Conversion | FFmpeg | OGG/WebM ↔ WAV/MP3 |
| Dashboard | Flask + Chart.js | Admin analytics panel |
| Database | SQLite | Conversation logging |
| Language | Python 3.11 | Core application |

---

## 📁 Project Structure

```
telco-connect-support-bot/
│
├── telegram_bot.py              # Telegram bot entry point (Milestone 3)
├── main.py                      # Terminal voice mode (Milestone 2)
├── requirements.txt             # Python dependencies
│
├── rag/                         # Retrieval-Augmented Generation
│   ├── ingest.py                #   FAQ chunking + FAISS indexing
│   └── retriever.py             #   Semantic search
│
├── llm/
│   └── chatbot.py               # Ollama Qwen 2.5 grounded chat
│
├── stt/
│   └── transcriber.py           # faster-whisper speech-to-text
│
├── tts/
│   └── speaker.py               # edge-tts text-to-speech + playback
│
├── audio/
│   └── recorder.py              # Microphone capture (terminal mode)
│
├── analysis/
│   └── sentiment.py             # HuggingFace sentiment analysis
│
├── db/
│   └── database.py              # SQLite conversation logging
│
├── utils/
│   └── audio_converter.py       # FFmpeg OGG ↔ WAV/MP3 wrapper
│
├── dashboard/
│   ├── app.py                   # Flask admin dashboard
│   ├── templates/
│   │   └── index.html           # Dashboard UI
│   └── static/
│       └── style.css            # Dark theme CSS
│
├── knowledge/
│   └── company_faq.txt          # Telecom company FAQ
│
├── indexes/                     # FAISS index + pickled chunks
│   ├── faiss.index
│   └── chunks.pkl
│
└── data/
    └── conversations.db         # SQLite database (auto-created)
```

---

## 🚀 Setup & Installation

### Prerequisites

- **Python 3.10+**
- **Ollama** with `qwen2.5:3b` model pulled (`ollama pull qwen2.5:3b`)
- **FFmpeg** installed and accessible
- **Telegram Bot Token** from [@BotFather](https://t.me/BotFather)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/telco-connect-support-bot.git
cd telco-connect-support-bot

# 2. Create virtual environment
python -m venv venv

# 3. Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Pull the LLM model
ollama pull qwen2.5:3b

# 6. Set your Telegram bot token
# Option A: Environment variable
set TELEGRAM_BOT_TOKEN=your_token_here        # Windows
export TELEGRAM_BOT_TOKEN=your_token_here     # Linux/macOS

# Option B: Edit telegram_bot.py directly (line 41)
```

---

## ▶️ Running

### Telegram Bot (Customer-Facing)

```bash
python telegram_bot.py
```

Then open Telegram, find your bot, and send a voice message!

### Admin Dashboard

```bash
python dashboard/app.py
```

Open **http://localhost:5000** in your browser.

### Terminal Mode (Development)

```bash
python main.py
```

Press Enter to record, speak, and get a voice response.

---

## 📸 Demo

### Telegram Voice Conversation
1. Send `/start` to the bot
2. Hold the mic button and ask: *"What happens if I miss my bill payment?"*
3. Bot transcribes your speech, retrieves relevant FAQ, generates a grounded answer, and **replies with a voice message**

### Admin Dashboard
- **Stats Cards** — Total conversations, positive/neutral/negative counts
- **Sentiment Chart** — Doughnut chart showing sentiment distribution
- **Escalation Alerts** — Highlighted negative interactions for review
- **Conversation Feed** — Full log with sentiment badges and timestamps

---

## 🔮 Future Improvements

- **Multi-language support** — Hindi, Hinglish (leveraging Qwen's multilingual capabilities)
- **Real-time voice calling** — WebRTC-based browser call simulation
- **Agent routing** — Specialized agents for billing, technical support, account management
- **Fine-tuned sentiment model** — Train on telecom-specific customer data
- **Ticket system** — Auto-create support tickets from negative interactions
- **Docker deployment** — Containerized setup for easy deployment
- **Evaluation metrics** — BLEU/ROUGE scores, retrieval accuracy, response latency tracking

---

## 📝 Resume Description

> Developed a **voice-based RAG customer support assistant** for a telecom company using **Whisper STT**, **Qwen 2.5 LLM** (Ollama), and **Edge-TTS**. Integrated with **Telegram** for real-time voice conversations. Added **sentiment analysis** (HuggingFace DistilBERT) to detect frustrated customers and built a **Flask admin dashboard** with conversation logging and analytics. Entire system runs locally with **zero API costs**.

---

## License

This project is for educational and portfolio purposes.
