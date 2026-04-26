import os
import json
import threading
import streamlit as st
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MindBridge – Learning Support AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Syne:wght@700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    padding-top: 0.5rem !important;
    max-width: 900px;
}

h1, h2, h3 {
    font-family: 'Syne', sans-serif;
}

/* App title */
.app-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.2rem;
}
.app-title {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #1a1a2e;
    margin: 0;
}
.app-subtitle {
    color: #6b7280;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

/* Score cards */
.score-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin: 1rem 0;
}
.score-card {
    background: #f9fafb;
    border-radius: 12px;
    padding: 12px 8px;
    text-align: center;
    border: 1px solid #e5e7eb;
}
.score-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9ca3af;
    margin-bottom: 4px;
}
.score-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    color: #1a1a2e;
}
.score-low  { color: #10b981; }
.score-med  { color: #f59e0b; }
.score-high { color: #ef4444; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #1a1a2e;
}
section[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}
section[data-testid="stSidebar"] .stButton button {
    background: #2d2d4e;
    border: 1px solid #3d3d6e;
    color: #e5e7eb !important;
    border-radius: 8px;
    width: 100%;
    margin-bottom: 6px;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: #3d3d6e;
}

/* Chat messages */
.stChatMessage {
    border-radius: 12px;
}

/* Info box */
.stAlert {
    border-radius: 10px;
}

/* Hide Streamlit header */
header[data-testid="stHeader"] {
    display: none;
}

/* Divider */
hr {
    border-color: #e5e7eb;
}

/* Flag badge */
.flag-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 8px;
}
.flag-reading  { background: #dbeafe; color: #1d4ed8; }
.flag-focus    { background: #fef3c7; color: #b45309; }
.flag-memory   { background: #ede9fe; color: #6d28d9; }
.flag-writing  { background: #d1fae5; color: #065f46; }
.flag-math     { background: #fee2e2; color: #b91c1c; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL = "llama-3.3-70b-versatile"

CATEGORIES = ["reading", "focus", "memory", "writing", "math"]

CATEGORY_INFO = {
    "reading":  {"icon": "📖", "label": "Reading",  "desc": "Decoding text, comprehension, fluency"},
    "focus":    {"icon": "🎯", "label": "Focus",    "desc": "Attention, staying on task, distractibility"},
    "memory":   {"icon": "🧠", "label": "Memory",   "desc": "Retention, recall, working memory"},
    "writing":  {"icon": "✍️",  "label": "Writing",  "desc": "Spelling, expression, organisation"},
    "math":     {"icon": "🔢", "label": "Math",     "desc": "Numbers, calculations, sequencing"},
}

SYSTEM_PROMPT = """You are MindBridge, a warm and supportive learning assistant. 
Your job is to have natural conversations with users to understand how they learn.
Ask follow-up questions about their study habits, challenges, and experiences.
Be friendly and conversational — like a knowledgeable friend, not a clinician.
NEVER diagnose. NEVER use clinical labels. Focus on patterns and strategies.
Keep responses concise (2–4 sentences max) unless the user asks for more detail."""

WELCOME = (
    "Hey! 👋 I'm MindBridge — I'm here to help you understand how you learn best. "
    "Tell me a bit about yourself: how do you usually study, and what feels hardest for you?"
)

# ── Session State Init ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "scores" not in st.session_state:
    st.session_state.scores = {cat: 0 for cat in CATEGORIES}

if "flags" not in st.session_state:
    st.session_state.flags = []  # list of (category, severity, snippet)

if "show_profile" not in st.session_state:
    st.session_state.show_profile = False

if "msg_count" not in st.session_state:
    st.session_state.msg_count = 0


# ── Helper Functions ───────────────────────────────────────────────────────────

def classify(text: str) -> dict:
    """Send user message to Groq for classification."""
    prompt = f"""Classify this text for learning difficulty signals.
Return ONLY a JSON object with keys: category (reading/focus/memory/writing/math/none), severity (low/medium/high), reason (one sentence, no clinical terms).
Be conservative — only flag genuine indicators.
Text: {text}"""

    try:
        res = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=80,
        )
        return json.loads(res.choices[0].message.content)
    except Exception:
        return {"category": "none", "severity": "low", "reason": ""}


def get_ai_reply(messages: list) -> str:
    """Get assistant reply using full conversation history."""
    try:
        res = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *messages,
            ],
            temperature=0.65,
        )
        return res.choices[0].message.content
    except Exception as e:
        return f"Sorry, something went wrong: {e}"


def get_profile_analysis() -> str:
    """Generate a plain-English summary of the user's learning profile."""
    scores = st.session_state.scores
    flags  = st.session_state.flags

    flag_summary = ""
    if flags:
        flag_summary = "\n".join(
            f"- {f['category'].title()} ({f['severity']} signal): {f['reason']}"
            for f in flags[-10:]  # last 10 flags
        )

    prompt = f"""Based on this learning profile, write a short friendly summary (3-5 sentences).
IMPORTANT: Higher scores mean MORE difficulty signals in that area, NOT strengths.
So a high reading score means the user is struggling with reading.
Be honest but encouraging. Do NOT diagnose. Use plain language.
Talk directly to the user.

Scores (higher = more struggle signals detected):
{json.dumps(scores, indent=2)}

Specific signals observed:
{flag_summary if flag_summary else 'None yet'}"""

    try:
        res = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )
        return res.choices[0].message.content
    except Exception:
        return "Not enough data yet. Keep chatting and your profile will fill in!"


def score_color(val: int) -> str:
    if val == 0:
        return "score-low"
    elif val <= 3:
        return "score-med"
    else:
        return "score-high"


def render_score_cards():
    cards_html = '<div class="score-grid">'
    for cat in CATEGORIES:
        info = CATEGORY_INFO[cat]
        val  = st.session_state.scores[cat]
        css  = score_color(val)
        cards_html += f"""
        <div class="score-card">
            <div style="font-size:1.3rem">{info['icon']}</div>
            <div class="score-label">{info['label']}</div>
            <div class="score-value {css}">{val}</div>
        </div>"""
    cards_html += "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)


# ── Layout ─────────────────────────────────────────────────────────────────────

# Sidebar
with st.sidebar:
    st.markdown("## 🧠 MindBridge")
    st.markdown("*Learning Support AI*")
    st.divider()

    st.markdown("### Navigation")
    if st.button("📊 Learning Profile"):
        st.session_state.show_profile = not st.session_state.show_profile

    st.divider()

    st.markdown("### How it works")
    st.markdown("""
MindBridge listens to how you describe your learning experience and picks up on patterns across five areas:

- 📖 **Reading**
- 🎯 **Focus**
- 🧠 **Memory**
- ✍️ **Writing**
- 🔢 **Math**

The more you share, the more accurate your profile becomes.
    """)

    st.divider()
    st.markdown("### Session")
    st.caption(f"Messages sent: {st.session_state.msg_count}")
    st.caption(f"Signals detected: {sum(st.session_state.scores.values())}")

    if st.button("🔄 Reset Session"):
        st.session_state.clear()
        st.rerun()


# Main area
st.markdown('<h1 class="app-title" style="margin:0 0 4px 0;padding:0">🧠 MindBridge</h1>', unsafe_allow_html=True)
st.markdown('<p class="app-subtitle">A learning support assistant — chat naturally, and I\'ll build your profile as we go.</p>', unsafe_allow_html=True)

# Profile panel (collapsible)
if st.session_state.show_profile:
    with st.container():
        st.markdown("### 📊 Your Learning Profile")
        render_score_cards()

        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown("**Signal breakdown:**")
            for cat in CATEGORIES:
                info = CATEGORY_INFO[cat]
                val  = st.session_state.scores[cat]
                if val > 0:
                    st.progress(min(val / 10, 1.0), text=f"{info['icon']} {info['label']}: {val} signal(s)")
                else:
                    st.progress(0.0, text=f"{info['icon']} {info['label']}: no signals yet")

        with col2:
            st.markdown("**AI Summary:**")
            if sum(st.session_state.scores.values()) > 0:
                with st.spinner("Analysing..."):
                    analysis = get_profile_analysis()
                st.info(analysis)
            else:
                st.info("Chat a bit more and your profile will appear here!")

        st.divider()

# Chat history + input
if not st.session_state.messages:
    st.session_state.messages.append({"role": "assistant", "content": WELCOME})

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("Tell me about how you learn…")

if user_input:
    # Render user message immediately
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.msg_count += 1

    results = {}

    def run_classify():
        results["classify"] = classify(user_input)

    snapshot = list(st.session_state.messages)

    def run_reply():
        results["reply"] = get_ai_reply(snapshot)

    t1 = threading.Thread(target=run_classify)
    t2 = threading.Thread(target=run_reply)
    t1.start(); t2.start()
    t1.join(); t2.join()

    result = results.get("classify", {})
    reply = results.get("reply", "Sorry, something went wrong.")

    cat = result.get("category", "none")
    sev = result.get("severity", "low")
    reason = result.get("reason", "")

    if cat in st.session_state.scores:
        increment = {"high": 3, "medium": 2, "low": 1}.get(sev, 0)
        st.session_state.scores[cat] += increment
        if increment > 0:
            st.session_state.flags.append({
                "category": cat,
                "severity": sev,
                "reason": reason,
                "message": user_input[:80],
            })
    st.session_state.messages.append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.write(reply)