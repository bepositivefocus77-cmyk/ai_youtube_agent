"""
YouTube Learning Agent — Streamlit App
APIs: Groq · Serper · Pinecone  (no OpenAI, no CrewAI)
Works on Python 3.14+
"""

from __future__ import annotations

import os
import re
import uuid
import time
import json
import datetime
import requests

import streamlit as st

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Learning Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.main-header {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6c63ff, #f50057);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.sub-header {
    color: #888;
    font-size: 1rem;
    margin-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar — API Keys
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔑 API Keys")
    st.caption("Stored in session only — never persisted.")
    groq_key     = st.text_input("Groq API Key",     type="password")
    serper_key   = st.text_input("Serper API Key",   type="password")
    pinecone_key = st.text_input("Pinecone API Key", type="password")

    keys_ok = bool(groq_key and serper_key and pinecone_key)
    if keys_ok:
        st.success("✅ All keys provided")
    else:
        st.warning("⚠️ Enter all three keys to proceed")

    st.divider()
    st.markdown("### ℹ️ About")
    st.markdown(
        "Analyses YouTube videos and generates:\n\n"
        "- 📝 Study notes\n- 🧪 Quizzes\n- 🎓 AI Tutor Q&A\n\n"
        "**Stack:** Groq · Serper · Pinecone\n\n"
        "No OpenAI. No CrewAI. Works on Python 3.14."
    )

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<p class="main-header">🎓 YouTube Learning Agent</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Transform any YouTube video into study notes, quizzes & an AI tutor — Groq · Serper · Pinecone</p>', unsafe_allow_html=True)

if not keys_ok:
    st.info("👈 Enter your API keys in the sidebar to get started.")
    st.stop()

# ─────────────────────────────────────────────
# Initialise Groq client
# ─────────────────────────────────────────────
@st.cache_resource
def get_groq_client(api_key: str):
    from groq import Groq
    return Groq(api_key=api_key)

@st.cache_resource
def get_pinecone_index(api_key: str):
    from pinecone import Pinecone, ServerlessSpec
    pc = Pinecone(api_key=api_key)
    INDEX_NAME = "youtube-memory"
    EMBED_DIM  = 384
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME, dimension=EMBED_DIM, metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(INDEX_NAME)

@st.cache_resource
def get_embed_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

with st.spinner("Loading models…"):
    try:
        groq_client   = get_groq_client(groq_key)
        pinecone_index = get_pinecone_index(pinecone_key)
        embed_model   = get_embed_model()
    except Exception as e:
        st.error(f"❌ Init failed: {e}")
        st.stop()

# ─────────────────────────────────────────────
# Groq LLM call
# ─────────────────────────────────────────────
MODEL = "llama-3.3-70b-versatile"

def groq_chat(system: str, user: str, max_tokens: int = 4096) -> str:
    """Single Groq chat completion with retry on rate limit."""
    for attempt in range(3):
        try:
            resp = groq_client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                max_tokens=max_tokens,
                temperature=0.7,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            err = str(e).lower()
            is_rate = any(k in err for k in ["rate_limit", "429", "too many", "quota"])
            if is_rate and attempt < 2:
                wait = 30 * (2 ** attempt)
                st.warning(f"Rate limited — waiting {wait}s… (attempt {attempt+1}/3)")
                time.sleep(wait)
            else:
                raise

# ─────────────────────────────────────────────
# Serper web search
# ─────────────────────────────────────────────
def web_search(query: str, num: int = 5) -> str:
    """Run a Serper search and return a formatted string of results."""
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            json={"q": query, "num": num},
            timeout=10,
        )
        data = resp.json()
        results = []
        for item in data.get("organic", [])[:num]:
            results.append(f"- {item.get('title','')}: {item.get('snippet','')}")
        return "\n".join(results) if results else "No results found."
    except Exception as e:
        return f"Search error: {e}"

# ─────────────────────────────────────────────
# Transcript utilities
# ─────────────────────────────────────────────
def extract_video_id(url: str) -> str | None:
    for p in [
        r"(?:v=|/)([0-9A-Za-z_-]{11})(?:[&?]|$)",
        r"youtu\.be/([0-9A-Za-z_-]{11})",
        r"embed/([0-9A-Za-z_-]{11})",
        r"shorts/([0-9A-Za-z_-]{11})",
    ]:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None

def get_transcript(url: str) -> tuple[str, str]:
    from youtube_transcript_api import YouTubeTranscriptApi, NoTranscriptFound, TranscriptsDisabled
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError(f"Cannot extract video ID from: {url}")
    try:
        ytt  = YouTubeTranscriptApi()
        data = ytt.fetch(video_id, languages=["en", "hi", "fr", "es", "de", "pt"])
        text = " ".join([s.text for s in data])
        return video_id, text
    except NoTranscriptFound:
        raise RuntimeError("No transcript found — captions may be disabled.")
    except TranscriptsDisabled:
        raise RuntimeError("Transcripts are disabled for this video.")
    except Exception as e:
        raise RuntimeError(f"Transcript error: {e}")

def chunk_transcript(text: str, chunk_size: int = 4000, overlap: int = 300) -> list[str]:
    words = text.split()
    chunks, step = [], chunk_size - overlap
    for i in range(0, len(words), step):
        chunks.append(" ".join(words[i : i + chunk_size]))
        if i + chunk_size >= len(words):
            break
    return chunks

# ─────────────────────────────────────────────
# Pinecone memory
# ─────────────────────────────────────────────
def store_memory(text: str, video_id: str, label: str = "result"):
    try:
        embedding = embed_model.encode(text).tolist()
        pinecone_index.upsert(
            vectors=[{
                "id": str(uuid.uuid4()),
                "values": embedding,
                "metadata": {
                    "text": text[:3000],
                    "video_id": video_id,
                    "label": label,
                    "stored_at": datetime.datetime.now().isoformat(),
                },
            }],
            namespace=video_id,
        )
    except Exception as e:
        st.warning(f"Memory store warning ({label}): {e}")

def query_memory(question: str, video_id: str, top_k: int = 3) -> list[str]:
    try:
        emb = embed_model.encode(question).tolist()
        res = pinecone_index.query(
            vector=emb, top_k=top_k, include_metadata=True, namespace=video_id
        )
        return [m["metadata"]["text"] for m in res["matches"]]
    except Exception as e:
        st.warning(f"Memory query warning: {e}")
        return []

# ─────────────────────────────────────────────
# Agent functions (replacing CrewAI agents)
# ─────────────────────────────────────────────
def run_research_agent(context_text: str) -> str:
    return groq_chat(
        system=(
            "You are an expert educational researcher specialising in AI, data science, "
            "programming and technology. Break down transcripts into clear structured content."
        ),
        user=(
            "Analyse this YouTube transcript thoroughly.\n\n"
            "TRANSCRIPT:\n" + context_text + "\n\n"
            "Provide:\n"
            "- Main topic and core argument\n"
            "- Key concepts and definitions\n"
            "- Important ideas and insights\n"
            "- Technical explanations\n"
            "- Real-world examples used\n"
            "- Connections to broader topics"
        ),
    )

def run_notes_agent(research: str, topic_hint: str) -> str:
    # Enrich with a quick web search
    search_results = web_search(f"{topic_hint} explained examples 2024")
    return groq_chat(
        system=(
            "You are a professional curriculum designer. Write clear, well-structured "
            "Markdown study notes. Use web search results to add real-world context."
        ),
        user=(
            "Using this research analysis, create professional Markdown study notes.\n\n"
            "RESEARCH:\n" + research + "\n\n"
            "ADDITIONAL WEB CONTEXT:\n" + search_results + "\n\n"
            "Format exactly as:\n"
            "# [Topic Title]\n\n"
            "## Summary\n(2-3 sentences)\n\n"
            "## Key Concepts\n(definitions + explanations)\n\n"
            "## Core Ideas\n(main points with sub-bullets)\n\n"
            "## Glossary\n(Term: definition)\n\n"
            "## Practical Takeaways\n(actionable insights)\n\n"
            "## Further Reading\n(3 related topics to explore)"
        ),
    )

def run_quiz_agent(research: str) -> str:
    return groq_chat(
        system=(
            "You are an experienced educational assessment designer. "
            "Create accurate, well-structured quizzes at multiple difficulty levels."
        ),
        user=(
            "Create a complete assessment from this research analysis.\n\n"
            "RESEARCH:\n" + research + "\n\n"
            "## Part A: Multiple Choice (10 questions)\n"
            "- 4 options (A/B/C/D) per question\n"
            "- 4 easy, 4 medium, 2 hard\n"
            "- State correct answer after each\n\n"
            "## Part B: Short Answer (5 questions)\n"
            "- Include model answers\n\n"
            "## Part C: Fill in the Blank (5 questions)\n"
            "- With answers"
        ),
    )

def run_tutor_agent(question: str, context: str) -> str:
    search_results = web_search(question)
    return groq_chat(
        system=(
            "You are a personalized AI tutor. Answer student questions clearly, "
            "grounding answers in the provided video context first, then web results."
        ),
        user=(
            f'Student question: "{question}"\n\n'
            "Context from video memory:\n" + context + "\n\n"
            "Additional web search results:\n" + search_results + "\n\n"
            "Answer directly and concisely (max 300 words). "
            "Use simple examples. If context is insufficient, say so."
        ),
        max_tokens=1024,
    )

# ─────────────────────────────────────────────
# Core pipeline
# ─────────────────────────────────────────────
def process_video(url: str) -> dict:
    start_time = time.time()

    # 1. Transcript
    video_id, transcript = get_transcript(url)
    chunks = chunk_transcript(transcript)
    context_text = "\n\n--- NEXT SECTION ---\n\n".join(chunks[:2])
    word_count = len(transcript.split())

    # Guess topic for web search enrichment
    topic_hint = groq_chat(
        system="You extract the topic of a video in 5 words or less.",
        user="What is this transcript about?\n\n" + transcript[:500],
        max_tokens=30,
    )

    # 2. Run agents sequentially
    research_output = run_research_agent(context_text)
    notes_output    = run_notes_agent(research_output, topic_hint)
    quiz_output     = run_quiz_agent(research_output)

    # 3. Store to Pinecone
    store_memory(research_output,   video_id, label="research")
    store_memory(notes_output,      video_id, label="notes")
    store_memory(quiz_output,       video_id, label="quiz")
    store_memory(transcript[:3000], video_id, label="transcript_excerpt")

    elapsed = round(time.time() - start_time, 1)

    return {
        "video_id": video_id,
        "url": url,
        "topic": topic_hint,
        "generated_at": datetime.datetime.now().isoformat(),
        "processing_time_seconds": elapsed,
        "word_counts": {
            "transcript": word_count,
            "research": len(research_output.split()),
            "notes": len(notes_output.split()),
            "quiz": len(quiz_output.split()),
        },
        "research": research_output,
        "notes": notes_output,
        "quiz": quiz_output,
    }

# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
if "result"       not in st.session_state: st.session_state.result       = None
if "chat_history" not in st.session_state: st.session_state.chat_history = []

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab_process, tab_notes, tab_quiz, tab_tutor, tab_export = st.tabs(
    ["🎬 Process Video", "📝 Study Notes", "🧪 Quiz", "🎓 AI Tutor", "📦 Export"]
)

# ═══════════════════════════════════════
# TAB 1 — Process Video
# ═══════════════════════════════════════
with tab_process:
    st.subheader("Process a YouTube Video")
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

    col1, col2 = st.columns([1, 3])
    with col1:
        process_btn = st.button("🚀 Process", type="primary", use_container_width=True)
    with col2:
        if st.session_state.result:
            st.success(f"✅ Last processed: `{st.session_state.result['video_id']}`")

    if process_btn:
        if not url.strip():
            st.error("Please enter a YouTube URL.")
        else:
            progress = st.progress(0, text="Fetching transcript…")
            try:
                progress.progress(15, text="Fetching transcript…")
                progress.progress(30, text="Running research agent…")
                result = None

                with st.spinner("Running agents — this takes 1–2 minutes…"):
                    result = process_video(url.strip())

                st.session_state.result = result
                st.session_state.chat_history = []
                progress.progress(100, text="Done!")

                st.success("🎉 Processing complete!")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("⏱ Time",       f"{result['processing_time_seconds']}s")
                c2.metric("📄 Transcript", f"{result['word_counts']['transcript']:,} words")
                c3.metric("📝 Notes",      f"{result['word_counts']['notes']:,} words")
                c4.metric("🧪 Quiz",       f"{result['word_counts']['quiz']:,} words")

            except Exception as e:
                progress.empty()
                st.error(f"❌ Error: {e}")

# ═══════════════════════════════════════
# TAB 2 — Study Notes
# ═══════════════════════════════════════
with tab_notes:
    st.subheader("📝 Study Notes")
    if not st.session_state.result:
        st.info("Process a video first.")
    else:
        r = st.session_state.result
        st.caption(f"Video: `{r['video_id']}` · Topic: {r.get('topic','')} · {r['generated_at'][:19]}")
        st.divider()
        st.markdown(r["notes"])
        with st.expander("🔬 View Research Analysis"):
            st.markdown(r["research"])

# ═══════════════════════════════════════
# TAB 3 — Quiz
# ═══════════════════════════════════════
with tab_quiz:
    st.subheader("🧪 Quiz")
    if not st.session_state.result:
        st.info("Process a video first.")
    else:
        st.caption(f"Video: `{st.session_state.result['video_id']}`")
        st.divider()
        st.markdown(st.session_state.result["quiz"])

# ═══════════════════════════════════════
# TAB 4 — AI Tutor
# ═══════════════════════════════════════
with tab_tutor:
    st.subheader("🎓 AI Tutor")
    if not st.session_state.result:
        st.info("Process a video first.")
    else:
        video_id = st.session_state.result["video_id"]
        st.caption(f"Asking about: `{video_id}`")

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask a question about the video…")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    chunks = query_memory(question, video_id, top_k=3)
                    context = "\n\n---\n\n".join(chunks) if chunks else "No memory found."
                    answer  = run_tutor_agent(question, context)
                st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

        if st.session_state.chat_history:
            if st.button("🗑 Clear chat"):
                st.session_state.chat_history = []
                st.rerun()

# ═══════════════════════════════════════
# TAB 5 — Export
# ═══════════════════════════════════════
with tab_export:
    st.subheader("📦 Export Results")
    if not st.session_state.result:
        st.info("Process a video first.")
    else:
        r = st.session_state.result
        md_content = (
            "# YouTube Learning Notes\n\n"
            f"**Video URL:** {r['url']}\n"
            f"**Video ID:** `{r['video_id']}`\n"
            f"**Topic:** {r.get('topic','')}\n"
            f"**Generated:** {r['generated_at'][:19]}\n"
            f"**Processing time:** {r['processing_time_seconds']}s\n\n"
            "---\n\n## Study Notes\n\n" + r["notes"] +
            "\n\n---\n\n## Research Analysis\n\n" + r["research"] +
            "\n\n---\n\n## Quiz\n\n" + r["quiz"]
        )
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇️ Download Markdown", md_content.encode("utf-8"),
                file_name=f"{r['video_id']}_notes.md", mime="text/markdown",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "⬇️ Download JSON", json.dumps(r, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"{r['video_id']}_data.json", mime="application/json",
                use_container_width=True,
            )

        st.divider()
        st.subheader("🔍 Search Pinecone Memory")
        search_q = st.text_input("Search query", placeholder="What are the key takeaways?")
        if st.button("Search") and search_q:
            chunks = query_memory(search_q, r["video_id"], top_k=3)
            if chunks:
                for i, chunk in enumerate(chunks, 1):
                    with st.expander(f"Result {i}"):
                        st.write(chunk)
            else:
                st.warning("No results found.")
