# Telco Connect — Quick-Start & Run Reference

A quick reference guide for starting and testing the **Telco Connect Customer Support Bot** after a break.

---

## 1. Telegram Bot Details

- **Bot Display Name:** Telco Connect Support
- **Bot Username:** `@TelcoConnectBot`
- **Direct Link:** https://t.me/TelcoConnectBot
- **Bot Token:** Already configured in [`telegram_bot.py`](telegram_bot.py) (line 43). You can override it anytime via the `TELEGRAM_BOT_TOKEN` environment variable.

---

## 2. Pre-Flight Checklist (Before Running)

Make sure these are in place before starting the bot:

1. **Ollama is running with `qwen2.5:3b`:**
   - Start the Ollama desktop app, or run `ollama serve` in a terminal.
   - Verify the model is installed:
     ```powershell
     ollama list
     ```
   - If `qwen2.5:3b` is missing, pull it:
     ```powershell
     ollama pull qwen2.5:3b
     ```

2. **FFmpeg is in your Downloads folder:**
   - [`utils/audio_converter.py`](utils/audio_converter.py) expects FFmpeg at:
     `C:\Users\Rishi Parikh\Downloads\ffmpeg.exe`
   - Quick check:
     ```powershell
     venv\Scripts\python.exe utils\audio_converter.py
     ```

3. **FAISS knowledge index exists:**
   - [`indexes/faiss.index`](indexes/faiss.index) and [`indexes/chunks.pkl`](indexes/chunks.pkl) are already built.
   - Only re-run ingestion if you edit [`knowledge/company_faq.txt`](knowledge/company_faq.txt):
     ```powershell
     venv\Scripts\python.exe rag\ingest.py
     ```

4. **Internet connection is active:**
   - Required for Telegram Bot polling and `edge-tts` voice generation.
   - Speech-to-text (`faster-whisper`), embeddings (`all-MiniLM-L6-v2`), FAISS retrieval, sentiment analysis (`tabularisai/robust-sentiment-analysis`), and the LLM (`qwen2.5:3b`) all run locally.

---

## 3. How to Run the Full System (Telegram Bot + Dashboard)

Open **two PowerShell / Command Prompt terminals** in:
`c:\Users\Rishi Parikh\Desktop\Customer Support Bot`

### Terminal 1 — Start the Telegram Voice Bot

```powershell
cd "c:\Users\Rishi Parikh\Desktop\Customer Support Bot"
venv\Scripts\python.exe telegram_bot.py
```

Wait until the terminal prints:
```text
All components ready. Starting Telegram bot...
Press Ctrl+C to stop.
```
*(First startup after a while may take 15–30 seconds to load Whisper, SentenceTransformer, and DistilBERT into memory.)*

Then open Telegram, go to **@TelcoConnectBot** (**Telco Connect Support**):
- Send `/start` to see the welcome message.
- Hold the mic button and send a voice message (or send a text message).
- Send `/clear` to reset your conversation history (last 5 turns are kept by default).

### Terminal 2 — Start the Admin Dashboard

```powershell
cd "c:\Users\Rishi Parikh\Desktop\Customer Support Bot"
venv\Scripts\python.exe dashboard\app.py
```

Open **http://localhost:5000** in your browser to view:
- Live conversation feed (logs stored in [`data/conversations.db`](data/conversations.db))
- Sentiment distribution chart (positive / neutral / negative)
- Negative-sentiment escalation alerts

---

## 4. Alternative: Terminal-Only Voice Mode (No Telegram)

If you want to test using your PC microphone and speakers directly without Telegram:

```powershell
cd "c:\Users\Rishi Parikh\Desktop\Customer Support Bot"
venv\Scripts\python.exe main.py
```

- Press **Enter** to record a **10-second** voice query.
- Type `text` to switch to typed input, `voice` to switch back, or `exit` to quit.

---

## 5. Useful Self-Tests & Troubleshooting

Run any component standalone inside `venv` if something isn't working:

| Check | Command |
|-------|---------|
| FFmpeg & audio conversion | `venv\Scripts\python.exe utils\audio_converter.py` |
| FAISS retrieval | `venv\Scripts\python.exe rag\retriever.py` |
| Ollama LLM response | `venv\Scripts\python.exe llm\chatbot.py` |
| Sentiment model | `venv\Scripts\python.exe analysis\sentiment.py` |
| SQLite database | `venv\Scripts\python.exe db\database.py` |
| Edge-TTS playback | `venv\Scripts\python.exe tts\speaker.py` |

### Common Issues
- **`Error communicating with LLM`:** Ollama isn't running or `qwen2.5:3b` isn't pulled. Start Ollama and run `ollama pull qwen2.5:3b`.
- **`FFmpeg not found`:** Confirm `ffmpeg.exe` is at `C:\Users\Rishi Parikh\Downloads\ffmpeg.exe` (or update `FFMPEG_PATH` in [`utils/audio_converter.py`](utils/audio_converter.py)).
- **`FAISS index or chunks file not found`:** Run `venv\Scripts\python.exe rag\ingest.py`.
- **Dashboard shows old data or port 5000 busy:** Stop any existing Python/Flask process on port 5000 and restart `dashboard\app.py`.
