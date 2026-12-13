"""
Text Assistant - a chat app on Groq (free tier) with memory.

Modes
  Ask             general questions, follow-ups remember the conversation
  Summarize       paste text, choose length and format, refine afterwards
  Write           generate a paragraph in a tone and length you pick
  Document Q&A    upload or paste a document, ask questions about it
  Issue Detector  paste an error, log, stack trace or code, get cause + fix + prevention

Memory
  - Every chat is saved to chat_memory.json next to this file (turn off in Settings, or set
    AI_ASSISTANT_PERSIST = "0" in env/secrets to make "off" the default on shared deployments).
  - Recent messages are sent to the model as-is; older ones are folded into a running
    summary so long conversations stay inside free-tier limits.

Run:
  pip install streamlit groq          (optional: pip install pypdf  for PDF upload)
  python -m streamlit run ai_text_assistant.py

API key (any one of):
  .streamlit/secrets.toml  ->  GROQ_API_KEY = "gsk_..."
  environment variable      GROQ_API_KEY
  the Settings box in the sidebar
"""

import io
import json
import math
import os
import re
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="Text Assistant", layout="centered",
                   initial_sidebar_state="expanded")

# ======================================================================================
# Constants
# ======================================================================================
MODELS = {
    "openai/gpt-oss-20b": "GPT-OSS 20B (default)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B",
    "llama-3.1-8b-instant": "Llama 3.1 8B (fastest)",
    "openai/gpt-oss-120b": "GPT-OSS 120B",
}
REASONING_HEADROOM = {"low": 800, "medium": 2000, "high": 4000}  # GPT-OSS thinks before answering
MAX_TOKEN_CAP = 6000        # keeps one request inside free-tier per-minute limits
MAX_INPUT_CHARS = 12000     # longest user message sent to the model
OLD_MSG_CHARS = 3000        # older messages are clipped to this in the context
COMPACT_TRIGGER = 20        # fold older messages into the summary past this many
KEEP_RECENT = 10            # ...but always keep this many recent messages verbatim
DOC_FULL_LIMIT = 7000       # documents shorter than this are sent whole
CHUNK_SIZE = 1000
MAX_DOC_CHARS = 300000
DATA_FILE = Path(os.environ.get("AI_ASSISTANT_DATA",
                                Path(__file__).with_name("chat_memory.json")))



def _persist_default():
    """Saving chats to disk is on by default; set AI_ASSISTANT_PERSIST=0 (env var or
    Streamlit secret) on a shared or public deployment to turn it off by default."""
    val = None
    try:
        if "AI_ASSISTANT_PERSIST" in st.secrets:
            val = str(st.secrets["AI_ASSISTANT_PERSIST"])
    except Exception:
        pass
    if val is None:
        val = os.environ.get("AI_ASSISTANT_PERSIST", "1")
    return val.strip().lower() not in ("0", "false", "no", "off")


PERSIST_DEFAULT = _persist_default()

MODES = ["Ask", "Summarize", "Write", "Document Q&A", "Issue Detector"]

MODE_HINTS = {
    "Ask": "Ask anything. Follow-up questions use the earlier conversation.",
    "Summarize": "Paste text to summarize. Afterwards say things like 'make it shorter'.",
    "Write": "Describe what to write, for example 'a paragraph about renewable energy'.",
    "Document Q&A": "Add a document, then ask questions. Answers come only from that document.",
    "Issue Detector": "Paste an error message, log, stack trace or code to find the cause and fix.",
}
PLACEHOLDERS = {
    "Ask": "Ask a question...",
    "Summarize": "Paste the text you want summarized...",
    "Write": "What should I write about?",
    "Document Q&A": "Ask a question about your document...",
    "Issue Detector": "Paste an error, log, stack trace or code...",
}
TEMP_DEFAULT = {"Ask": 0.5, "Summarize": 0.3, "Write": 0.8, "Document Q&A": 0.2,
                "Issue Detector": 0.2}

# (key, label, choices, default)
OPTIONS = {
    "Ask": [("style", "Answer style", ["Concise", "Detailed", "Beginner-friendly"], "Concise")],
    "Summarize": [
        ("length", "Length", ["Short", "Medium", "Detailed"], "Medium"),
        ("format", "Format", ["Paragraph", "Bullet points", "Key takeaways"], "Paragraph"),
    ],
    "Write": [
        ("tone", "Tone", ["Neutral", "Formal", "Friendly", "Persuasive", "Humorous"], "Neutral"),
        ("length", "Length", ["Short (~60 words)", "Medium (~120 words)", "Long (~220 words)"],
         "Medium (~120 words)"),
    ],
    "Document Q&A": [
        ("answer", "Answer style", ["Concise", "Detailed"], "Concise"),
        ("quote", "Quote evidence", ["On", "Off"], "On"),
    ],
    "Issue Detector": [
        ("area", "Area", ["Auto-detect", "Python", "JavaScript / Node", "Java", "SQL / Database",
                          "Web / API", "DevOps / Logs", "Plain text"], "Auto-detect"),
    ],
}

STOPWORDS = set(
    "a an the and or but if then else of to in on at by for with from as is are was were be been "
    "being it its this that these those i you he she we they them his her our your their my me us "
    "not no do does did have has had will would can could should may might must about into over "
    "than so such very also just more most other some any each which who whom what when where why "
    "how all both few many much own same too up down out off again further once here there only "
    "while during before after above below between through".split()
)

SAMPLE_TEXT = (
    "Remote work has changed how many companies operate. Employees save commuting time and often "
    "report better focus on solo tasks, while employers can hire from a much wider pool of talent "
    "and reduce office costs. However, remote teams face real challenges: spontaneous conversations "
    "that spark ideas become rarer, new hires find it harder to learn unwritten norms, and the "
    "boundary between work and home can blur, leading some people to work longer hours. Many "
    "organizations now use a hybrid model, with a few fixed days in the office for collaboration "
    "and the remaining days at home for deep work."
)
SAMPLE_ERROR = (
    "My script crashes with this error:\n\n"
    "cart = [{'price': 10, 'qty': 2}, {'price': 5}]\n"
    "total = sum(item['price'] * item['qty'] for item in cart)\n\n"
    "Traceback (most recent call last):\n"
    "  File \"app.py\", line 2, in <module>\n"
    "    total = sum(item['price'] * item['qty'] for item in cart)\n"
    "  File \"app.py\", line 2, in <genexpr>\n"
    "    total = sum(item['price'] * item['qty'] for item in cart)\n"
    "KeyError: 'qty'"
)
FOLLOWUPS = {
    "Ask": ["Give me an example", "Explain it more simply", "Go deeper"],
    "Summarize": ["Make it shorter", "Use bullet points", "List action items"],
    "Write": ["Make it more formal", "Make it shorter", "Add a concrete example"],
    "Document Q&A": ["Summarize the document", "What are the key points?", "Any numbers or dates?"],
    "Issue Detector": ["Show the corrected code", "How do I prevent this?", "Explain it simply"],
}
EXAMPLES = [
    ("Explain a concept", "Ask", "Ask",
     "Explain the difference between TCP and UDP using a simple analogy."),
    ("Summarize a text", "Summarize", "Summarize", SAMPLE_TEXT),
    ("Write a paragraph", "Write", "Write",
     "Write a paragraph about why consistent sleep matters for students."),
    ("Detect an issue", "Issue Detector", "Issue Detector", SAMPLE_ERROR),
]

# ======================================================================================
# Styling
# ======================================================================================
st.markdown(
    """
    <style>
    .block-container {max-width: 880px; padding-top: 1.2rem; padding-bottom: 7rem;}
    header[data-testid="stHeader"] {background: transparent;}
    footer, .stDeployButton, [data-testid="stAppDeployButton"] {visibility: hidden;}

    /* hero banner */
    .hero {background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%); color: #fff;
           border-radius: 18px; padding: 1.2rem 1.5rem; margin-bottom: 1rem;
           box-shadow: 0 10px 28px rgba(79, 70, 229, 0.28);}
    .hero-title {font-size: 1.75rem; font-weight: 750; letter-spacing: -0.02em; line-height: 1.2;}
    .hero-sub {opacity: 0.93; font-size: 0.95rem; margin-top: 0.25rem;}
    .hero-chips {margin-top: 0.7rem;}
    .chip {display: inline-block; background: rgba(255,255,255,0.18);
           border: 1px solid rgba(255,255,255,0.32); color: #fff; padding: 0.15rem 0.65rem;
           border-radius: 999px; font-size: 0.76rem; margin-right: 0.4rem;}
    .tag {display: inline-block; background: rgba(79,70,229,0.12); color: #4F46E5;
          padding: 0.1rem 0.55rem; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
          margin-bottom: 0.3rem;}
    .mode-hint {color: #6b7280; font-size: 0.92rem; margin: 0.1rem 0 0.7rem 0;}
    .tiny {color: #8b8f98; font-size: 0.74rem; letter-spacing: 0.06em; margin: 0.6rem 0 0.2rem 0;}
    .footer-note {text-align: center; color: #9ca3af; font-size: 0.75rem; margin-top: 1.5rem;}

    /* chat bubbles (translucent so they work in light and dark themes) */
    [data-testid="stChatMessage"] {border-radius: 14px; padding: 0.8rem 1rem; margin-bottom: 0.55rem;
        background: rgba(127,127,127,0.06); border: 1px solid rgba(127,127,127,0.18);}
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: rgba(79,70,229,0.09); border-color: rgba(79,70,229,0.22);}

    /* cards and buttons */
    div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
    .stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 500;}
    .stButton > button[kind="primary"] {background: linear-gradient(135deg, #4F46E5, #7C3AED);
        border: none; color: #fff;}
    [data-testid="stChatInput"] {border-radius: 14px;}
    [data-testid="stExpander"] {border-radius: 12px;}

    /* sidebar */
    .brand {display: flex; align-items: center; gap: 0.65rem; margin: 0.2rem 0 0.9rem 0;}
    .brand-mark {width: 36px; height: 36px; border-radius: 11px; color: #fff; font-weight: 800;
        background: linear-gradient(135deg, #4F46E5, #7C3AED); display: flex;
        align-items: center; justify-content: center; font-size: 1.1rem;}
    .brand-name {font-weight: 750; font-size: 1.08rem; letter-spacing: -0.01em;}
    [class*="st-key-chatactive_"] button {background: rgba(79,70,229,0.16) !important;
        border: 1px solid #4F46E5 !important; font-weight: 650;}

    /* loading pulse */
    .thinking {color: #6b7280; animation: pulse 1.2s ease-in-out infinite;}
    @keyframes pulse {0%, 100% {opacity: 0.35;} 50% {opacity: 1;}}
    </style>
    """,
    unsafe_allow_html=True,
)

# ======================================================================================
# Persistence
# ======================================================================================
def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def load_chats():
    """Return (chats, current_id, notice)."""
    if not DATA_FILE.exists():
        return {}, None, None
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        chats = data.get("chats", {})
        if not isinstance(chats, dict):
            raise ValueError("bad format")
        return chats, data.get("current"), None
    except Exception:
        try:
            DATA_FILE.replace(DATA_FILE.with_suffix(".bak"))
        except OSError:
            pass
        return {}, None, ("warning", "Your saved chats could not be read, so a fresh start was "
                                     "made. The old file was kept as chat_memory.bak.")


def save_chats():
    if not st.session_state.get("persist", PERSIST_DEFAULT):
        return
    try:
        tmp = DATA_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"chats": st.session_state.chats,
                                   "current": st.session_state.current}), encoding="utf-8")
        os.replace(tmp, DATA_FILE)
        st.session_state.save_error = None
    except OSError as e:
        st.session_state.save_error = str(e)


# ======================================================================================
# State
# ======================================================================================
persist_initial = st.session_state.get("persist", PERSIST_DEFAULT)
if "chats" not in st.session_state:
    chats_loaded, current_loaded, load_notice = load_chats() if persist_initial else ({}, None, None)
    st.session_state.chats = chats_loaded
    st.session_state.current = current_loaded if current_loaded in chats_loaded else None
    if load_notice:
        st.session_state.notice = load_notice
for _k, _v in {"needs_reply": False, "last_error": None, "mode": "Ask", "diag": {},
               "save_error": None}.items():
    st.session_state.setdefault(_k, _v)


def new_chat(force=False):
    chats = st.session_state.chats
    cur = chats.get(st.session_state.current)
    if cur and not cur["messages"] and not force:
        return  # reuse the empty chat instead of piling up blank ones
    cid = uuid.uuid4().hex[:8]
    chats[cid] = {"id": cid, "title": "New chat", "created": now_iso(), "updated": now_iso(),
                  "messages": [], "summary": "", "summarized_upto": 0, "doc": None}
    st.session_state.current = cid
    st.session_state.needs_reply = False
    st.session_state.last_error = None
    save_chats()


if not st.session_state.chats or st.session_state.current not in st.session_state.chats:
    new_chat(force=True)


def cur():
    return st.session_state.chats[st.session_state.current]


def default_opts(mode):
    return {k: d for k, _label, _choices, d in OPTIONS[mode]}


def add_user_message(chat, text, mode, opts):
    chat["messages"].append({"role": "user", "content": text, "mode": mode, "opts": opts,
                             "ts": now_iso()})
    if chat["title"] == "New chat":
        title = re.sub(r"\s+", " ", text).strip()
        chat["title"] = (title[:42] + "...") if len(title) > 42 else (title or "New chat")
    chat["updated"] = now_iso()
    st.session_state.needs_reply = True
    st.session_state.last_error = None
    save_chats()


# ---- callbacks -----------------------------------------------------------------------
def cb_new_chat():
    new_chat()


def cb_switch(cid):
    st.session_state.current = cid
    st.session_state.needs_reply = False
    st.session_state.last_error = None
    save_chats()


def cb_delete():
    chats = st.session_state.chats
    chats.pop(st.session_state.current, None)
    st.session_state.needs_reply = False
    st.session_state.last_error = None
    if chats:
        st.session_state.current = max(chats.values(), key=lambda c: c["updated"])["id"]
        save_chats()
    else:
        new_chat(force=True)


def cb_clear():
    chat = cur()
    chat.update(messages=[], summary="", summarized_upto=0, title="New chat")
    st.session_state.needs_reply = False
    st.session_state.last_error = None
    save_chats()


def cb_reset_memory():
    chat = cur()
    chat["summary"] = ""
    chat["summarized_upto"] = len(chat["messages"])
    save_chats()


def cb_example(mode, prompt):
    st.session_state.mode = mode
    add_user_message(cur(), prompt, mode, default_opts(mode))


def cb_followup(text):
    chat = cur()
    last_u = next((m for m in reversed(chat["messages"]) if m["role"] == "user"), None)
    mode_ = last_u.get("mode", "Ask") if last_u else "Ask"
    opts_ = dict(last_u.get("opts", {})) if last_u else default_opts(mode_)
    st.session_state.mode = mode_
    add_user_message(chat, text, mode_, opts_)


def cb_regenerate():
    chat = cur()
    while chat["messages"] and chat["messages"][-1]["role"] == "assistant":
        chat["messages"].pop()
    chat["summarized_upto"] = min(chat["summarized_upto"], len(chat["messages"]))
    st.session_state.needs_reply = True
    st.session_state.last_error = None
    save_chats()


def cb_retry():
    st.session_state.needs_reply = True
    st.session_state.last_error = None


def cb_remove_doc():
    cur()["doc"] = None
    save_chats()


def cb_open_usage():
    st.session_state.open_usage = True


def collect_usage(scope):
    chats = [cur()] if scope == "This chat" else list(st.session_state.chats.values())
    return [dict(r, chat=c["title"]) for c in chats for r in c.get("usage", [])]


def usage_panel():
    scope = st.radio("Show", ["This chat", "All chats"], horizontal=True, key="usage_scope")
    rows = collect_usage(scope)
    if not rows:
        st.info("No usage recorded yet. Send a message, then open this again.")
        return
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts").reset_index(drop=True)
    df["n"] = df.index + 1
    replies = df[df["kind"] == "reply"]

    speed = None
    timed = replies[replies["ms"] > 0]
    if not timed.empty:
        speed = (timed["completion"] / (timed["ms"] / 1000)).mean()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total tokens", f"{int(df['total'].sum()):,}")
    m2.metric("Requests", len(df))
    m3.metric("Avg per reply", f"{int(replies['total'].mean()):,}" if not replies.empty else "n/a")
    m4.metric("Avg speed", f"{speed:.0f} tok/s" if speed else "n/a")

    all_rows = collect_usage("All chats")
    today = pd.Timestamp.now().normalize()
    used_today = int(sum(r["total"] for r in all_rows if pd.Timestamp(r["ts"]) >= today))
    budget = st.number_input("Daily token budget (your own limit)", 1000, 10_000_000, 200_000,
                             10_000, key="daily_budget")
    st.progress(min(used_today / budget, 1.0),
                text=f"Today: {used_today:,} of {budget:,} tokens ({used_today / budget:.0%})")
    st.caption("Groq's free-tier limits are per model. Check your exact numbers at "
               "console.groq.com/settings/limits and enter your limit above.")

    t1, t2, t3, t4 = st.tabs(["Per request", "Over time", "By mode", "By day"])
    with t1:
        long = df.melt(id_vars=["n", "mode", "model", "kind"], value_vars=["prompt", "completion"],
                       var_name="type", value_name="tokens")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X(field="n", type="ordinal", title="Request #"),
            y=alt.Y(field="tokens", type="quantitative", title="Tokens"),
            color=alt.Color(field="type", type="nominal", title=None),
            tooltip=["n", "mode", "model", "type", "tokens"]), use_container_width=True)
        st.caption("Prompt = what was sent (your message, memory, document excerpts). "
                   "Completion = what came back, including hidden reasoning on GPT-OSS models.")
    with t2:
        df["cumulative"] = df["total"].cumsum()
        st.altair_chart(alt.Chart(df).mark_line(point=True).encode(
            x=alt.X(field="ts", type="temporal", title="Time"),
            y=alt.Y(field="cumulative", type="quantitative", title="Cumulative tokens"),
            tooltip=["ts", "mode", "total", "cumulative"]).interactive(), use_container_width=True)
    with t3:
        by_mode = df.groupby("mode", as_index=False)["total"].sum()
        st.altair_chart(alt.Chart(by_mode).mark_bar().encode(
            x=alt.X(field="total", type="quantitative", title="Tokens"),
            y=alt.Y(field="mode", type="nominal", sort="-x", title=None),
            tooltip=["mode", "total"]), use_container_width=True)
        st.caption("Memory = tokens spent summarizing older messages.")
    with t4:
        df["day"] = df["ts"].dt.strftime("%Y-%m-%d")
        by_day = df.groupby("day", as_index=False)["total"].sum().tail(14)
        st.altair_chart(alt.Chart(by_day).mark_bar().encode(
            x=alt.X(field="day", type="nominal", title="Day"),
            y=alt.Y(field="total", type="quantitative", title="Tokens"),
            tooltip=["day", "total"]), use_container_width=True)

    if df["est"].any():
        st.caption("Some values are estimates (about 4 characters per token) because the API "
                   "did not report usage for those requests.")
    with st.expander("Raw data"):
        cols = ["ts", "chat", "kind", "mode", "model", "prompt", "completion", "total", "ms", "est"]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)
        st.download_button("Download CSV", df[cols].to_csv(index=False),
                           file_name="token_usage.csv", mime="text/csv")


# ======================================================================================
# Sidebar
# ======================================================================================
def get_api_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">T</div>'
                '<div class="brand-name">Text Assistant</div></div>', unsafe_allow_html=True)
    st.button("+ New chat", type="primary", use_container_width=True, on_click=cb_new_chat)

    st.markdown('<span class="tiny">YOUR CHATS</span>', unsafe_allow_html=True)
    ordered = sorted(st.session_state.chats.values(), key=lambda c: c["updated"], reverse=True)
    for c in ordered[:15]:
        active = c["id"] == st.session_state.current
        st.button(c["title"], key=f"{'chatactive' if active else 'chat'}_{c['id']}",
                  use_container_width=True, on_click=cb_switch, args=(c["id"],))
    if len(ordered) > 15:
        st.caption(f"Showing the 15 most recent of {len(ordered)} chats.")

    st.button("Token usage", use_container_width=True, on_click=cb_open_usage)
    st.divider()
    env_key = get_api_key()
    with st.expander("Settings", expanded=not env_key):
        api_key = env_key or st.text_input("Groq API key", type="password",
                                           help="Free key at console.groq.com/keys")
        model = st.selectbox("Model", list(MODELS), format_func=lambda m: MODELS[m])
        effort = st.selectbox("Reasoning effort (GPT-OSS)", ["low", "medium", "high"], index=0,
                              help="Lower is faster and uses fewer tokens.")
        auto_temp = st.checkbox("Automatic creativity per mode", value=True,
                                help="Low for summaries and debugging, higher for writing.")
        manual_temp = st.slider("Temperature", 0.0, 1.5, 0.5, 0.05, disabled=auto_temp)
        max_out = st.slider("Max answer length (tokens)", 256, 4000, 1500, 128,
                            help="Reasoning headroom is added automatically for GPT-OSS models.")
        st.toggle("Save chats on this computer", value=PERSIST_DEFAULT, key="persist",
                  help="Turn off on a shared or public deployment so chats are not written "
                       "to disk.")
        if st.session_state.save_error:
            st.warning(f"Could not save chats: {st.session_state.save_error}")

    chat_now = cur()
    with st.expander("Memory"):
        total = len(chat_now["messages"])
        in_ctx = total - min(chat_now["summarized_upto"], total)
        st.caption(f"{total} messages in this chat. The AI currently sees the last {in_ctx} "
                   f"in full" + (" plus a summary of earlier ones." if chat_now["summary"] else "."))
        if chat_now["summary"]:
            st.markdown("**Summary of earlier conversation**")
            st.write(chat_now["summary"])
        st.button("Reset AI memory", on_click=cb_reset_memory, use_container_width=True,
                  help="The AI forgets everything before now. Your visible history stays.")

    with st.expander("Chat actions"):
        md_lines = [f"# {chat_now['title']}\n"]
        for m in chat_now["messages"]:
            who = "You" if m["role"] == "user" else "Assistant"
            md_lines.append(f"## {who} ({m.get('mode', '')})\n\n{m['content']}\n")
        safe = re.sub(r"[^A-Za-z0-9._ -]", "", chat_now["title"]).strip() or "chat"
        st.download_button("Download as Markdown", "\n".join(md_lines), file_name=f"{safe}.md",
                           mime="text/markdown", use_container_width=True,
                           disabled=not chat_now["messages"])
        st.download_button("Download as JSON", json.dumps(chat_now, indent=2),
                           file_name=f"{safe}.json", mime="application/json",
                           use_container_width=True, disabled=not chat_now["messages"])
        st.button("Clear messages", on_click=cb_clear, use_container_width=True)
        with st.popover("Delete this chat", use_container_width=True):
            st.write("This permanently removes the chat.")
            st.button("Yes, delete", type="primary", on_click=cb_delete)

if not api_key:
    st.title("Text Assistant")
    st.info("Add your Groq API key under Settings in the sidebar to get started. "
            "You can create a free one at console.groq.com/keys.")
    st.stop()

client = Groq(api_key=api_key, timeout=60, max_retries=0)  # retries are handled below


# ======================================================================================
# Groq helpers: errors, streaming, summarizing
# ======================================================================================
def is_oss():
    return model.startswith("openai/gpt-oss")


def token_budget(base):
    headroom = REASONING_HEADROOM[effort] if is_oss() else 0
    return min(base + headroom, MAX_TOKEN_CAP)


def classify_error(e):
    """Turn any exception into a friendly, actionable description."""
    status = getattr(e, "status_code", None)
    name = type(e).__name__
    msg = str(e)
    low = msg.lower()
    info = {"title": "Something went wrong", "message": msg[:500], "hint": None,
            "retryable": False, "wait": None, "status": status, "type": name}
    if status == 429 or "rate limit" in low:
        wait = None
        try:
            wait = float(getattr(e, "response").headers.get("retry-after"))
        except Exception:
            pass
        info.update(title="Rate limit reached", wait=wait,
                    retryable=wait is None or wait <= 20,
                    hint="The free tier limits how much you can send per minute and per day. "
                         + (f"Try again in about {int(wait)} seconds. " if wait else
                            "Wait a few seconds and retry. ")
                         + "Switching to Llama 3.1 8B in Settings gives you more room.")
    elif status in (401, 403) or "invalid api key" in low:
        info.update(title="API key rejected",
                    hint="Check the key in Settings or create a new one at console.groq.com/keys.")
    elif status == 413 or "too large" in low or "reduce your message" in low:
        info.update(title="Message too large",
                    hint="Send a shorter text, or lower the max answer length in Settings.")
    elif status == 404 or "decommissioned" in low or "does not exist" in low:
        info.update(title="Model unavailable",
                    hint="This model is not available to your key. Pick another one in Settings.")
    elif status == 400:
        info.update(title="Request rejected",
                    hint="Try a shorter message or a different model in Settings.")
    elif (status and status >= 500) or "overloaded" in low:
        info.update(title="Groq is having trouble", retryable=True,
                    hint="This is on Groq's side and usually clears quickly. Retry in a moment.")
    elif "connection" in name.lower() or "timeout" in name.lower():
        info.update(title="Cannot reach Groq", retryable=True,
                    hint="Check your internet connection (and any VPN or firewall), then retry.")
    return info


def build_kwargs(messages, temperature, max_tokens, stream):
    kw = dict(model=model, messages=messages, temperature=temperature,
              max_completion_tokens=max_tokens, stream=stream)
    if is_oss():
        kw["extra_body"] = {"reasoning_effort": effort}
    return kw


def open_stream(messages, temperature, max_tokens, notify):
    """Open a streaming completion, retrying transient failures. Returns (stream, error)."""
    last = None
    for attempt in range(3):
        try:
            return client.chat.completions.create(
                **build_kwargs(messages, temperature, max_tokens, True)), None
        except Exception as e:
            last = classify_error(e)
            last["traceback"] = traceback.format_exc()
            if last["retryable"] and attempt < 2:
                wait = last["wait"] or 1.5 * (2 ** attempt)
                notify(f"{last['title']}. Retrying in {int(math.ceil(wait))}s...")
                time.sleep(wait)
                continue
            break
    return None, last


def _get(obj, key):
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def extract_usage(chunk):
    """Groq reports token usage on the last streamed chunk (x_groq.usage)."""
    u = _get(chunk, "usage") or _get(_get(chunk, "x_groq"), "usage")
    if u and _get(u, "total_tokens"):
        return {"prompt": _get(u, "prompt_tokens") or 0,
                "completion": _get(u, "completion_tokens") or 0,
                "total": _get(u, "total_tokens")}
    return None


def token_stream(stream, state):
    try:
        for chunk in stream:
            usage = extract_usage(chunk)
            if usage:
                state["usage"] = usage
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            piece = ch.delta.content
            if piece:
                yield piece
            if ch.finish_reason:
                state["finish"] = ch.finish_reason
    except Exception as e:
        state["error"] = classify_error(e)
        state["error"]["traceback"] = traceback.format_exc()


def quick_call(messages, base_tokens=500, temperature=0.2):
    """Non-streaming helper. Returns (text, error)."""
    t0 = time.perf_counter()
    try:
        r = client.chat.completions.create(
            **build_kwargs(messages, temperature, token_budget(base_tokens), False))
        u = r.usage
        st.session_state["_quick_usage"] = ({
            "prompt": getattr(u, "prompt_tokens", 0) or 0,
            "completion": getattr(u, "completion_tokens", 0) or 0,
            "total": getattr(u, "total_tokens", 0) or 0,
            "ms": round((time.perf_counter() - t0) * 1000)} if u else None)
        return (r.choices[0].message.content or "").strip(), None
    except Exception as e:
        info = classify_error(e)
        info["traceback"] = traceback.format_exc()
        return "", info


def record_usage(chat, kind, mode, usage, ctx_chars, out_chars, ms):
    """Store one usage record on the chat. Falls back to an estimate (~4 chars/token)."""
    usage = usage or {}
    est = not usage.get("total")
    prompt = usage.get("prompt") or int(ctx_chars / 4)
    completion = usage.get("completion") or int(out_chars / 4)
    rec = {"ts": now_iso(), "kind": kind, "mode": mode, "model": model,
           "prompt": prompt, "completion": completion,
           "total": usage.get("total") or (prompt + completion),
           "ms": ms, "est": est}
    log = chat.setdefault("usage", [])
    log.append(rec)
    del log[:-500]
    return rec


# ======================================================================================
# Document retrieval (simple keyword scoring, no extra packages)
# ======================================================================================
def tokenize(s):
    return [w for w in re.findall(r"[a-z0-9']+", s.lower()) if len(w) > 2 and w not in STOPWORDS]


def chunk_text(text, size=CHUNK_SIZE, overlap=150):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, i = [], 0
    while i < len(text):
        end = min(len(text), i + size)
        if end < len(text):
            cut = max(text.rfind("\n", i, end), text.rfind(". ", i, end))
            if cut > i + size * 0.5:
                end = cut + 1
        chunks.append(text[i:end].strip())
        if end >= len(text):
            break
        i = max(end - overlap, i + 1)
    return [c for c in chunks if c]


def retrieve(query, chunks, k=4):
    """Return a list of (part_number, text) for the chunks that best match the query."""
    qtok = set(tokenize(query))
    if not qtok or len(chunks) <= k:
        return list(enumerate(chunks[:k], 1))
    counts = [Counter(tokenize(c)) for c in chunks]
    df = Counter()
    for c in counts:
        df.update(c.keys())
    n = len(chunks)
    scored = []
    for i, c in enumerate(counts):
        s = sum((1 + math.log(c[t])) * math.log(1 + n / df[t]) for t in qtok if c[t])
        scored.append((s, i))
    top = sorted(scored, reverse=True)[:k]
    if top[0][0] == 0:
        return list(enumerate(chunks[:k], 1))
    return [(i + 1, chunks[i]) for i in sorted(i for s, i in top if s > 0)]


def read_upload(f):
    name, data = f.name, f.getvalue()
    if name.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            raise RuntimeError("PDF support needs one extra package. Run: pip install pypdf")
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
    else:
        text = data.decode("utf-8", errors="ignore")
    text = text.strip()
    if not text:
        raise RuntimeError("No readable text found. Scanned PDFs and images are not supported.")
    return name, text[:MAX_DOC_CHARS]


# ======================================================================================
# Prompt building
# ======================================================================================
BASE_PROMPT = (
    "You are a clear, accurate and friendly assistant. Use the earlier conversation to stay "
    "consistent and to understand follow-ups. If you are unsure, say so instead of guessing, "
    "and never invent facts, quotes or sources."
)


def mode_prompt(mode, o, chat, query):
    """Return (system_text, sources) for a mode."""
    sources = []
    if mode == "Ask":
        style = {
            "Concise": "Answer concisely, in under 120 words unless more is truly needed.",
            "Detailed": "Give a thorough, well-structured answer with headings or bullets where useful.",
            "Beginner-friendly": "Explain simply, as to a beginner, with a short example or analogy.",
        }[o.get("style", "Concise")]
        return BASE_PROMPT + "\n\nMode: answer the user's question.\n" + style, sources

    if mode == "Summarize":
        length = {"Short": "2 to 3 sentences", "Medium": "about 80 to 120 words",
                  "Detailed": "a detailed summary of about 200 to 300 words"}[o.get("length", "Medium")]
        fmt = {"Paragraph": "Write it as flowing prose.",
               "Bullet points": "Write it as clear bullet points.",
               "Key takeaways": "Write 'Key takeaways' as bullets, then 'Action items' if any exist."
               }[o.get("format", "Paragraph")]
        return BASE_PROMPT + (
            "\n\nMode: summarize. The user's latest message is the text to summarize, unless it "
            "is clearly a follow-up instruction about an earlier summary (for example 'shorter' or "
            "'as bullets'); in that case revise the earlier summary. "
            f"Target length: {length}. {fmt} Stay faithful to the text and add nothing that is not in it."
        ), sources

    if mode == "Write":
        length = {"Short (~60 words)": "about 60 words", "Medium (~120 words)": "about 120 words",
                  "Long (~220 words)": "about 220 words"}[o.get("length", "Medium (~120 words)")]
        tone = o.get("tone", "Neutral").lower()
        return BASE_PROMPT + (
            f"\n\nMode: writing. Write a single, well-structured paragraph of {length} in a {tone} "
            "tone about what the user describes. If the user later asks for changes, revise the "
            "previous paragraph. Output only the paragraph, with no preamble."
        ), sources

    if mode == "Issue Detector":
        area = o.get("area", "Auto-detect")
        return BASE_PROMPT + (
            "\n\nMode: issue detector. You are a senior engineer helping debug. The user pastes an "
            "error message, stack trace, log, code, configuration, or text with problems. "
            f"Area: {area}. Reply with exactly these sections in markdown:\n"
            "**Summary** (one sentence)\n"
            "**Severity** (Low, Medium, High or Critical, with a one-line reason)\n"
            "**What went wrong** (the root cause in plain language)\n"
            "**Evidence** (quote the specific lines that show it)\n"
            "**How to fix** (numbered steps, with corrected code in a code block when relevant)\n"
            "**How to prevent it** (2 to 3 short points)\n"
            "If key information is missing, add a final section **What I need** listing exactly "
            "what to share. Never invent log lines or details that were not provided."
        ), sources

    # Document Q&A
    doc = chat.get("doc")
    if not doc:
        return BASE_PROMPT, sources
    text = doc["text"]
    if len(text) <= DOC_FULL_LIMIT:
        body = text
    else:
        picked = retrieve(query, chunk_text(text))
        body = "\n\n".join(f"[Part {n}]\n{t}" for n, t in picked)
        sources = [f"Part {n}: {t}" for n, t in picked]
    style = "Be concise." if o.get("answer", "Concise") == "Concise" else "Be thorough and structured."
    quote = (" When helpful, support your answer with a short quote (under 20 words) from the "
             "document." if o.get("quote", "On") == "On" else "")
    return BASE_PROMPT + (
        "\n\nMode: document question answering. Answer using ONLY the document excerpts below. "
        "If the answer is not in them, say you could not find it in the document and do not "
        f"guess. {style}{quote}\n\n"
        f"Document: {doc['name']}\n----- DOCUMENT EXCERPTS -----\n{body}\n----- END -----"
    ), sources


def build_context(chat, system):
    upto = min(chat["summarized_upto"], len(chat["messages"]))
    window = chat["messages"][upto:]
    if chat.get("summary"):
        system += ("\n\nMemory of the earlier part of this conversation (summary):\n"
                   + chat["summary"])
    msgs = []
    truncated = False
    for i, m in enumerate(window):
        limit = MAX_INPUT_CHARS if i == len(window) - 1 else OLD_MSG_CHARS
        content = m["content"]
        if len(content) > limit:
            content = content[:limit] + "\n[...clipped]"
            truncated = truncated or i == len(window) - 1
        msgs.append({"role": m["role"], "content": content})
    return [{"role": "system", "content": system}] + msgs, truncated


def maybe_compact(chat):
    """Fold older messages into the running summary so the context stays small."""
    upto = min(chat["summarized_upto"], len(chat["messages"]))
    window = chat["messages"][upto:]
    if len(window) <= COMPACT_TRIGGER:
        return
    k = len(window) - KEEP_RECENT
    while k < len(window) and window[k]["role"] != "user":
        k += 1
    fold = window[:k]
    if not fold:
        return
    transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:1200]}" for m in fold)
    text, err = quick_call([
        {"role": "system", "content":
            "You maintain a compact memory of a conversation. Merge the previous summary with the "
            "new messages into one updated summary of at most 200 words. Keep names, facts, "
            "decisions, user preferences and open questions. Output only the summary."},
        {"role": "user", "content":
            f"Previous summary:\n{chat.get('summary') or '(none)'}\n\nNew messages:\n{transcript}"},
    ], base_tokens=450)
    if text:
        chat["summary"] = text
        chat["summarized_upto"] = upto + len(fold)
        qu = st.session_state.get("_quick_usage") or {}
        record_usage(chat, "memory", "Memory", qu, len(transcript) + 1200, len(text), qu.get("ms", 0))
        save_chats()
    elif err:
        st.session_state.diag["compact_error"] = err


# ======================================================================================
# Reply generation
# ======================================================================================
def generate_reply(chat):
    last_user = next((m for m in reversed(chat["messages"]) if m["role"] == "user"), None)
    if not last_user:
        st.session_state.needs_reply = False
        return
    mode, opts = last_user.get("mode", "Ask"), last_user.get("opts", {})
    users = [m["content"] for m in chat["messages"] if m["role"] == "user"][-2:]
    system, sources = mode_prompt(mode, opts, chat, " ".join(users))
    context, truncated = build_context(chat, system)
    ctx_chars = sum(len(m["content"]) for m in context)
    t0 = time.perf_counter()
    temperature = TEMP_DEFAULT[mode] if auto_temp else manual_temp
    max_tokens = token_budget(max_out)

    st.session_state.needs_reply = False
    st.session_state.notice = None
    with st.chat_message("assistant"):
        ph = st.empty()
        ph.markdown('<span class="thinking">Thinking...</span>', unsafe_allow_html=True)
        stream, err = open_stream(context, temperature, max_tokens, lambda s: ph.markdown(f"_{s}_"))
        if err:
            ph.empty()
            st.session_state.last_error = err
            st.rerun()
        state, text = {}, ""
        for piece in token_stream(stream, state):
            text += piece
            ph.markdown(text + " ▌")
        ph.markdown(text) if text else ph.empty()

    problem = None
    if state.get("error"):
        problem = state["error"]
        if text:
            problem = dict(problem, title="Response was interrupted",
                           hint="The partial answer is kept below. Use Regenerate to try again.")
    elif not text:
        problem = {"title": "The model returned an empty answer",
                   "message": f"Finish reason: {state.get('finish')}",
                   "hint": "GPT-OSS models use part of the token budget for reasoning. Raise "
                           "'Max answer length' or set Reasoning effort to low in Settings."}
    elif state.get("finish") == "length":
        st.session_state.notice = (
            "warning", "The answer was cut off at the length limit. Raise 'Max answer length' in "
                       "Settings, or ask me to continue.")

    if text:
        rec = record_usage(chat, "reply", mode, state.get("usage"), ctx_chars, len(text),
                           round((time.perf_counter() - t0) * 1000))
        chat["messages"].append({"role": "assistant", "content": text, "mode": mode,
                                 "ts": now_iso(), "sources": sources, "tokens": rec["total"],
                                 "partial": bool(state.get("error"))})
        chat["updated"] = now_iso()
        save_chats()
        with st.spinner("Updating memory..."):
            maybe_compact(chat)
    if truncated and not st.session_state.notice:
        st.session_state.notice = (
            "info", f"Your message was long, so only the first {MAX_INPUT_CHARS:,} characters "
                    "were sent to the model.")
    st.session_state.last_error = problem
    st.rerun()


# ======================================================================================
# Main page
# ======================================================================================
chat = cur()
if st.session_state.pop("open_usage", False):
    if hasattr(st, "dialog"):
        st.dialog("Token usage", width="large")(usage_panel)()
    else:
        st.session_state.show_usage = True
if st.session_state.get("show_usage"):
    with st.expander("Token usage", expanded=True):
        usage_panel()
        st.button("Close", key="close_usage",
                  on_click=lambda: st.session_state.update(show_usage=False))

n_msgs = len(chat["messages"])
memory_chip = f"{n_msgs} messages remembered" if n_msgs else "Memory on"
chat_tokens = sum(r.get("total", 0) for r in chat.get("usage", []))
token_chip = f"{chat_tokens:,} tokens used" if chat_tokens else "No tokens used yet"
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-title">Text Assistant</div>
      <div class="hero-sub">Ask, summarize, write, question your documents and debug errors.
      It remembers the conversation.</div>
      <div class="hero-chips"><span class="chip">{MODELS[model]}</span>
      <span class="chip">{memory_chip}</span> <span class="chip">{token_chip}</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if hasattr(st, "segmented_control"):
    st.segmented_control("Mode", MODES, key="mode", label_visibility="collapsed")
else:
    st.radio("Mode", MODES, horizontal=True, key="mode", label_visibility="collapsed")
mode = st.session_state.get("mode") or "Ask"
st.markdown(f'<div class="mode-hint"><b>{mode}</b>: {MODE_HINTS[mode]}</div>',
            unsafe_allow_html=True)

# Mode options live in a collapsed panel whose title shows the current choices
current_choices = " | ".join(str(st.session_state.get(f"opt_{mode}_{k}", d))
                             for k, _label, _choices, d in OPTIONS[mode])
opts = {}
with st.expander(f"Options: {current_choices}"):
    cols = st.columns(len(OPTIONS[mode]))
    for col, (key, label, choices, default) in zip(cols, OPTIONS[mode]):
        opts[key] = col.selectbox(label, choices, index=choices.index(default),
                                  key=f"opt_{mode}_{key}")

# Document panel
if mode == "Document Q&A":
    doc = chat.get("doc")
    with st.container(border=True):
        if doc:
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**Document:** {doc['name']}  \n"
                        f"<span class='tiny'>{len(doc['text'].split()):,} words</span>",
                        unsafe_allow_html=True)
            c2.button("Remove", on_click=cb_remove_doc, key="rm_doc")
        else:
            up = st.file_uploader("Upload a document (txt, md, csv, log, json, py or pdf)",
                                  type=["txt", "md", "csv", "log", "json", "py", "pdf"],
                                  key=f"up_{chat['id']}")
            if up is not None:
                try:
                    name, text = read_upload(up)
                    chat["doc"] = {"name": name, "text": text}
                    save_chats()
                    st.rerun()
                except Exception as e:
                    st.error(str(e))
            pasted = st.text_area("...or paste text", height=120, key=f"paste_{chat['id']}")
            if st.button("Use pasted text", disabled=not pasted.strip()):
                chat["doc"] = {"name": "Pasted text", "text": pasted.strip()[:MAX_DOC_CHARS]}
                save_chats()
                st.rerun()

# One-time notices
notice = st.session_state.pop("notice", None)
if notice:
    getattr(st, notice[0])(notice[1])

# Conversation
if not chat["messages"] and not st.session_state.needs_reply:
    st.markdown("#### How can I help today?")
    st.caption("Pick an example to see it in action, or choose a mode above and start typing.")
    ex_cols = st.columns(2)
    for i, (title, ex_mode, _m, prompt) in enumerate(EXAMPLES):
        with ex_cols[i % 2].container(border=True):
            st.markdown(f'<span class="tag">{ex_mode}</span>', unsafe_allow_html=True)
            st.markdown(f"**{title}**")
            st.caption(MODE_HINTS[ex_mode])
            st.button("Try this example", key=f"ex_{i}", on_click=cb_example,
                      args=(ex_mode, prompt), use_container_width=True)

for m in chat["messages"]:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.caption(m.get("mode", ""))
        st.markdown(m["content"])
        if m["role"] == "assistant":
            st.caption(f"{m.get('mode', '')}  |  {len(m['content'].split())} words"
                       + (f"  |  {m['tokens']:,} tokens" if m.get("tokens") else ""))
            if m.get("partial"):
                st.caption("This answer was interrupted.")
            if m.get("sources"):
                with st.expander("Document excerpts used"):
                    for s in m["sources"]:
                        st.text(s[:600] + ("..." if len(s) > 600 else ""))

if st.session_state.needs_reply:
    generate_reply(chat)

# Error panel and actions
err = st.session_state.last_error
if err:
    st.error(f"**{err['title']}**\n\n{err['message']}")
    if err.get("hint"):
        st.info(err["hint"])
    with st.expander("Technical details"):
        st.code(f"type: {err.get('type')}\nstatus: {err.get('status')}\n\n"
                f"{err.get('traceback', err['message'])}", language="text")
    if chat["messages"] and chat["messages"][-1]["role"] == "user":
        st.button("Retry", type="primary", on_click=cb_retry)
if chat["messages"] and chat["messages"][-1]["role"] == "assistant":
    a1, a2 = st.columns([1, 4])
    a1.button("Regenerate", on_click=cb_regenerate)
    with a2.expander("Copy text"):
        st.code(chat["messages"][-1]["content"], language=None)

if (not err and chat["messages"] and chat["messages"][-1]["role"] == "assistant"):
    last_u = next((m for m in reversed(chat["messages"]) if m["role"] == "user"), None)
    fu_mode = last_u.get("mode", "Ask") if last_u else "Ask"
    st.markdown('<div class="tiny">QUICK FOLLOW-UPS</div>', unsafe_allow_html=True)
    fu_cols = st.columns(len(FOLLOWUPS[fu_mode]))
    for i, (col, text) in enumerate(zip(fu_cols, FOLLOWUPS[fu_mode])):
        col.button(text, key=f"fu_{len(chat['messages'])}_{i}", on_click=cb_followup,
                   args=(text,), use_container_width=True)

st.markdown('<div class="footer-note">Powered by Groq. Answers can contain mistakes, so check '
            'anything important.</div>', unsafe_allow_html=True)

# Diagnostics (collapsed by default)
with st.sidebar:
    with st.expander("Diagnostics"):
        st.caption(f"Model: {model}\n\nChats file: {DATA_FILE}")
        if st.button("Test connection", use_container_width=True):
            t0 = time.perf_counter()
            text, e = quick_call([{"role": "user", "content": "Reply with exactly: OK"}],
                                 base_tokens=64, temperature=0)
            ms = round((time.perf_counter() - t0) * 1000)
            if e:
                st.error(f"{e['title']}: {e['message']}")
                if e.get("hint"):
                    st.info(e["hint"])
            else:
                st.success(f"Connected in {ms} ms. Reply: {text or '(empty)'}")
        if st.session_state.diag.get("compact_error"):
            ce = st.session_state.diag["compact_error"]
            st.warning(f"Memory summary failed last time: {ce['title']}")

# Input
placeholder = PLACEHOLDERS[mode]
if mode == "Document Q&A" and not chat.get("doc"):
    placeholder = "Add a document above first..."
prompt = st.chat_input(placeholder, disabled=(mode == "Document Q&A" and not chat.get("doc")))
if prompt and prompt.strip():
    add_user_message(chat, prompt.strip(), mode, dict(opts))
    st.rerun()