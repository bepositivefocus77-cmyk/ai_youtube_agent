# 🎓 YouTube Learning Agent

> **Transform any YouTube video into a complete learning experience — powered by Groq, Serper & Pinecone.**

Paste a YouTube link. Get structured study notes, a full quiz, an AI tutor, and exportable PDFs — all in under 2 minutes.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📝 **Study Notes** | Auto-generated Markdown notes: Summary, Key Concepts, Core Ideas, Glossary, Takeaways |
| 🧪 **Quiz Generator** | 20-question assessment — MCQs, Short Answer & Fill-in-the-Blank at 3 difficulty levels |
| 🎓 **AI Tutor** | Chat with the video — answers grounded in transcript memory + live web search |
| 📦 **Export** | Download notes as Markdown or full data as JSON |
| 🧠 **Vector Memory** | Transcript stored in Pinecone for semantic retrieval across sessions |

---

## 🏗️ Architecture

```
YouTube URL
    │
    ▼
youtube-transcript-api          ← Fetch captions (EN/HI/FR/ES/DE/PT)
    │
    ▼
Research Agent (Groq LLaMA 3.3-70B)   ← Deep content analysis
    │
    ├──► Notes Agent   + Serper Web Search  →  Structured Markdown Notes
    │
    ├──► Quiz Agent                         →  MCQ + Short Answer + Fill-in-Blank
    │
    └──► Pinecone (all-MiniLM-L6-v2)        →  Vector memory for AI Tutor
                        │
                        ▼
              AI Tutor (RAG + Web Search)   ←  Real-time Q&A
```

---

## 🛠️ Tech Stack

- **LLM** — [Groq](https://groq.com) · LLaMA 3.3-70B-Versatile (fast inference, no OpenAI dependency)
- **Web Search** — [Serper](https://serper.dev) (Google Search API)
- **Vector DB** — [Pinecone](https://pinecone.io) Serverless (AWS us-east-1)
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
- **Frontend** — [Streamlit](https://streamlit.io)
- **Transcripts** — `youtube-transcript-api`

> No OpenAI. No CrewAI. Works on Python 3.14+.

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/youtube-learning-agent.git
cd youtube-learning-agent
```

### 2. Install dependencies

```bash
pip install streamlit groq pinecone sentence-transformers youtube-transcript-api requests
```

### 3. Run the app

```bash
streamlit run youtube_learning_agent.py
```

### 4. Add your API keys in the sidebar

You'll need:

| Key | Get it from |
|---|---|
| **Groq API Key** | [console.groq.com](https://console.groq.com) — Free tier available |
| **Serper API Key** | [serper.dev](https://serper.dev) — 2,500 free searches/month |
| **Pinecone API Key** | [app.pinecone.io](https://app.pinecone.io) — Free serverless tier |

> Keys are stored in session only and never persisted.

---

## 📸 App Preview

```
🎬 Process Video  |  📝 Study Notes  |  🧪 Quiz  |  🎓 AI Tutor  |  📦 Export
```

- Paste any YouTube URL → click **🚀 Process**
- Processing takes **1–2 minutes** (transcript fetch + 3 LLM agent calls)
- Switch tabs to view Notes, take the Quiz, or chat with the AI Tutor
- Export results as `.md` or `.json`

---

## 📁 Project Structure

```
youtube-learning-agent/
│
├── youtube_learning_agent.py   # Main Streamlit app (single file)
└── README.md
```

---

## ⚙️ How It Works

1. **Transcript Fetch** — Extracts captions using `youtube-transcript-api`, supporting 6 languages
2. **Chunking** — Splits transcript into 4,000-word chunks with 300-word overlap
3. **Research Agent** — Groq LLM analyses the transcript: main topic, key concepts, technical explanations, real-world examples
4. **Notes Agent** — Transforms research output into structured Markdown notes, enriched with a Serper web search
5. **Quiz Agent** — Generates a 20-question assessment at easy/medium/hard levels
6. **Pinecone Storage** — Research, notes, quiz, and transcript excerpt are embedded and stored as vectors
7. **AI Tutor** — Semantic search over Pinecone memory + Serper web search → grounded answers via Groq

---

## 🔮 Roadmap

- [ ] PDF export with `fpdf2`
- [ ] Multi-video comparison mode
- [ ] Support for Whisper transcription (videos without captions)
- [ ] Flashcard generator
- [ ] Progress tracking per video

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT © 2025

---

<p align="center">Built with ❤️ using Groq · Serper · Pinecone · Streamlit</p>
