"""
AI Suite — six Groq-powered tools in one Streamlit app.

Tools:
  1. AI Application Health Checker & Smart Response Generator
  2. AI Customer Support Assistant
  3. AI Code Review Assistant
  4. AI Quiz Generator
  5. AI Product Recommendation System
  6. AI Interview Preparation Assistant

Run:  streamlit run app.py
"""

import json
import os
import time

import streamlit as st
from groq import Groq

# ──────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Groq AI Suite", layout="wide")

# Production models available on Groq's free tier (rate-limited, no card needed)
FREE_MODELS = {
    "openai/gpt-oss-20b": "GPT-OSS 20B - reasoning, fast (default)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B - strong general quality",
    "llama-3.1-8b-instant": "Llama 3.1 8B - fastest, highest daily limits",
    "openai/gpt-oss-120b": "GPT-OSS 120B - strongest reasoning",
}


def get_api_key() -> str:
    """Key lookup order: Streamlit secrets → env var → sidebar input."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


# ──────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Groq AI Suite")
    tool = st.radio(
        "Choose a tool",
        [
            "Health Checker & Smart Response",
            "Customer Support Assistant",
            "Code Review Assistant",
            "Quiz Generator",
            "Product Recommendations",
            "Interview Preparation",
        ],
    )
    st.divider()
    api_key = get_api_key() or st.text_input(
        "Groq API key", type="password", help="Free key at console.groq.com/keys"
    )
    model = st.selectbox(
        "Model", list(FREE_MODELS), format_func=lambda m: FREE_MODELS[m]
    )
    temperature = st.slider("Temperature", 0.0, 1.5, 0.5, 0.1)
    st.caption("Free tier is rate-limited per model. If you hit a 429 error, "
               "wait a minute or switch to Llama 3.1 8B.")

if not api_key:
    st.info("Enter your Groq API key in the sidebar to get started. "
            "Get one free at https://console.groq.com/keys")
    st.stop()

client = Groq(api_key=api_key)


# ──────────────────────────────────────────────────────────────
# Groq helpers
# ──────────────────────────────────────────────────────────────
def chat(messages, json_mode=False, max_tokens=2048, temp=None, mdl=None):
    """Single (non-streaming) completion. Returns text."""
    kwargs = dict(
        model=mdl or model,
        messages=messages,
        temperature=temperature if temp is None else temp,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except Exception as e:
        st.error(f"Groq API error: {e}")
        st.stop()


def stream_chat(messages, max_tokens=2048):
    """Generator yielding text chunks — use with st.write_stream."""
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as e:
        yield f"\n\nGroq API error: {e}"


def chat_json(system, user, max_tokens=3000):
    """Ask for JSON and parse it safely."""
    raw = chat(
        [{"role": "system", "content": system + "\nRespond with valid JSON only."},
         {"role": "user", "content": user}],
        json_mode=True, max_tokens=max_tokens, temp=0.4,
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        st.error("The model returned invalid JSON. Try again or switch model.")
        with st.expander("Raw output"):
            st.code(raw)
        st.stop()


# ══════════════════════════════════════════════════════════════
# 1. HEALTH CHECKER & SMART RESPONSE GENERATOR
# ══════════════════════════════════════════════════════════════
def health_checker():
    st.header("AI Application Health Checker & Smart Response Generator")
    tab1, tab2, tab3 = st.tabs(["API Health Check", "Log / Error Analyzer", "Smart Response Generator"])

    # --- Live health check of the Groq API + each model
    with tab1:
        st.write("Pings each free-tier model and measures latency and throughput.")
        if st.button("Run health check", type="primary"):
            # Connectivity / auth
            t0 = time.perf_counter()
            try:
                available = {m.id for m in client.models.list().data}
                st.success(f"API reachable & key valid "
                           f"({(time.perf_counter() - t0) * 1000:.0f} ms, "
                           f"{len(available)} models visible)")
            except Exception as e:
                st.error(f"API unreachable or key invalid: {e}")
                return

            rows = []
            progress = st.progress(0.0)
            for i, m in enumerate(FREE_MODELS):
                status, latency, tps, note = "—", None, None, ""
                if m not in available:
                    status, note = "Not listed", "Model not visible to this key"
                else:
                    try:
                        t0 = time.perf_counter()
                        r = client.chat.completions.create(
                            model=m,
                            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
                            max_tokens=512, temperature=0,
                        )
                        latency = (time.perf_counter() - t0) * 1000
                        out_tokens = r.usage.completion_tokens if r.usage else 0
                        tps = out_tokens / (latency / 1000) if latency else 0
                        status = "Healthy"
                        note = (r.choices[0].message.content or "").strip()[:40]
                    except Exception as e:
                        msg = str(e)
                        status = "Rate limited" if "429" in msg else "Error"
                        note = msg[:80]
                rows.append({
                    "Model": m, "Status": status,
                    "Latency (ms)": round(latency) if latency else None,
                    "Tokens/sec": round(tps) if tps else None,
                    "Reply / note": note,
                })
                progress.progress((i + 1) / len(FREE_MODELS))
            st.dataframe(rows, use_container_width=True, hide_index=True)

            healthy = [r for r in rows if r["Status"] == "Healthy"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Healthy models", f"{len(healthy)}/{len(rows)}")
            if healthy:
                fastest = min(healthy, key=lambda r: r["Latency (ms)"])
                c2.metric("Fastest", fastest["Model"].split("/")[-1])
                c3.metric("Best latency", f'{fastest["Latency (ms)"]} ms')

    # --- Paste app logs, get diagnosis
    with tab2:
        st.write("Paste logs, a stack trace or error messages from your app for an AI diagnosis.")
        app_desc = st.text_input("What does the app do? (optional)",
                                 placeholder="Flask REST API with PostgreSQL")
        logs = st.text_area("Logs / errors", height=220,
                            placeholder="Traceback (most recent call last): ...")
        if st.button("Diagnose", type="primary", disabled=not logs.strip()):
            system = (
                "You are a senior SRE. Analyze application logs and report on app health. "
                "Structure your answer in markdown with these sections:\n"
                "## Health Status (one of: Healthy / Degraded / Critical, with one-line reason)\n"
                "## Issues Found (each with severity, evidence line, and likely root cause)\n"
                "## Recommended Fixes (concrete steps or code)\n"
                "## Monitoring Suggestions"
            )
            user = f"App: {app_desc or 'not specified'}\n\nLogs:\n```\n{logs[:12000]}\n```"
            st.write_stream(stream_chat([{"role": "system", "content": system},
                                         {"role": "user", "content": user}]))

    # --- Smart Response Generator
    with tab3:
        st.write("Generate a polished response to any message, in the tone and format you pick.")
        incoming = st.text_area("Message / prompt to respond to", height=140,
                                placeholder="Hi, our deployment failed last night and users saw 500 errors. What happened?")
        c1, c2, c3 = st.columns(3)
        tone = c1.selectbox("Tone", ["Professional", "Friendly", "Empathetic", "Concise", "Technical", "Formal"])
        fmt = c2.selectbox("Format", ["Email", "Chat message", "Status-page update", "Bullet summary", "Detailed explanation"])
        n_variants = c3.number_input("Variants", 1, 3, 1)
        context = st.text_input("Extra context (optional)",
                                placeholder="Root cause was an expired DB certificate; fixed at 03:10 UTC")
        if st.button("Generate response", type="primary", disabled=not incoming.strip()):
            system = (f"You write high-quality responses. Tone: {tone}. Format: {fmt}. "
                      "Be accurate; never invent facts not given in the context.")
            for i in range(n_variants):
                if n_variants > 1:
                    st.subheader(f"Variant {i + 1}")
                st.write_stream(stream_chat([
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"Message:\n{incoming}\n\nContext: {context or 'none'}"},
                ], max_tokens=1024))


# ══════════════════════════════════════════════════════════════
# 2. CUSTOMER SUPPORT ASSISTANT
# ══════════════════════════════════════════════════════════════
DEFAULT_KB = """Company: ShopEase (online electronics store)
- Shipping: free over ₹999; standard 3–5 business days; express 1–2 days for ₹149.
- Returns: 10-day return window for unused items in original packaging. Refund in 5–7 business days.
- Warranty: 1-year manufacturer warranty on all electronics.
- Payment: UPI, cards, net banking, COD (COD up to ₹10,000).
- Order tracking: via 'My Orders' page or tracking link in confirmation email.
- Support hours: 9 AM – 9 PM IST, all days. Email: support@shopease.example
"""


def customer_support():
    st.header("AI Customer Support Assistant")
    with st.expander("Knowledge base & settings", expanded=False):
        kb = st.text_area("Company knowledge base (the bot only answers from this)",
                          DEFAULT_KB, height=200)
        bot_name = st.text_input("Assistant name", "Ava")
        escalate = st.checkbox("Flag conversations that need a human agent", True)

    if "support_msgs" not in st.session_state:
        st.session_state.support_msgs = [
            {"role": "assistant", "content": f"Hi! I'm {bot_name}. How can I help you today?"}]

    col_a, col_b = st.columns([1, 5])
    if col_a.button("New chat"):
        st.session_state.support_msgs = [
            {"role": "assistant", "content": f"Hi! I'm {bot_name}. How can I help you today?"}]
        st.rerun()

    for m in st.session_state.support_msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if prompt := st.chat_input("Type your question…"):
        st.session_state.support_msgs.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        system = (
            f"You are {bot_name}, a warm, concise customer-support agent.\n"
            f"Answer ONLY using this knowledge base:\n---\n{kb}\n---\n"
            "If the answer isn't in the knowledge base, say you don't have that information "
            "and offer to connect the customer with a human agent. Never invent policies, "
            "order details or prices. Ask for an order ID when relevant. Keep replies under 120 words."
        )
        history = st.session_state.support_msgs[-12:]  # keep context small for free-tier limits
        with st.chat_message("assistant"):
            reply = st.write_stream(stream_chat(
                [{"role": "system", "content": system}] + history, max_tokens=512))
        st.session_state.support_msgs.append({"role": "assistant", "content": reply})

        if escalate:
            verdict = chat_json(
                "Classify a customer-support message.",
                f'Customer message: "{prompt}"\n'
                'Return {"sentiment": "positive|neutral|negative|angry", '
                '"intent": "<short label>", "needs_human": true|false}',
                max_tokens=500,
            )
            badge = "Escalate to human" if verdict.get("needs_human") else "Bot can handle"
            st.caption(f"Sentiment: **{verdict.get('sentiment')}** · Intent: "
                       f"**{verdict.get('intent')}** · {badge}")


# ══════════════════════════════════════════════════════════════
# 3. CODE REVIEW ASSISTANT
# ══════════════════════════════════════════════════════════════
def code_review():
    st.header("AI Code Review Assistant")
    c1, c2 = st.columns([1, 2])
    language = c1.selectbox("Language", ["Auto-detect", "Python", "JavaScript", "TypeScript", "Java",
                                          "C", "C++", "Go", "Rust", "SQL", "Other"])
    focus = c2.multiselect("Focus areas",
                           ["Bugs", "Security", "Performance", "Readability", "Best practices", "Tests"],
                           default=["Bugs", "Security", "Readability"])

    uploaded = st.file_uploader("Upload a source file (optional)",
                                type=["py", "js", "ts", "java", "c", "cpp", "go", "rs", "sql", "txt"])
    default_code = uploaded.read().decode("utf-8", errors="ignore") if uploaded else ""
    code = st.text_area("…or paste code here", value=default_code, height=300,
                        placeholder="def get_user(id):\n    query = f\"SELECT * FROM users WHERE id={id}\"\n    ...")

    mode = st.radio("Output", ["Full review", "Review + fixed code", "Explain this code"], horizontal=True)

    if st.button("Review code", type="primary", disabled=not code.strip()):
        if mode == "Explain this code":
            system = ("You are a patient senior engineer. Explain the code step by step for a "
                      "computer-science student: purpose, how it works, key concepts, complexity.")
        else:
            system = (
                "You are a meticulous senior code reviewer. Review the code focusing on: "
                f"{', '.join(focus) or 'general quality'}.\n"
                "Output markdown:\n"
                "## Summary — one paragraph + overall score /10\n"
                "## Issues — a table with columns: Severity (High/Medium/Low), Line(s), Category, Problem, Suggested fix\n"
                "## Strengths\n"
            )
            if mode == "Review + fixed code":
                system += "## Improved Code — the full corrected code in one fenced code block, with brief comments on changes\n"
            system += "Be specific; reference actual lines. Don't invent issues."
        user = f"Language: {language}\n\n```\n{code[:15000]}\n```"
        st.write_stream(stream_chat([{"role": "system", "content": system},
                                     {"role": "user", "content": user}], max_tokens=4096))


# ══════════════════════════════════════════════════════════════
# 4. QUIZ GENERATOR
# ══════════════════════════════════════════════════════════════
def quiz_generator():
    st.header("AI Quiz Generator")
    c1, c2, c3 = st.columns([2, 1, 1])
    topic = c1.text_input("Topic", placeholder="RSA cryptography, TCP/IP, Python decorators…")
    difficulty = c2.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    n_q = c3.number_input("Questions", 3, 15, 5)
    source = st.text_area("Or paste notes / text to generate from (optional)", height=100)

    if st.button("Generate quiz", type="primary", disabled=not (topic.strip() or source.strip())):
        data = chat_json(
            "You are an expert teacher who writes accurate multiple-choice quizzes.",
            f"Create {n_q} {difficulty.lower()} multiple-choice questions on: {topic or 'the text below'}.\n"
            + (f"Base the questions strictly on this text:\n{source[:8000]}\n" if source.strip() else "")
            + 'Return {"questions": [{"question": str, "options": [4 strings], '
              '"answer_index": 0-3, "explanation": str}]}. Exactly one correct option each.',
            max_tokens=4000,
        )
        qs = [q for q in data.get("questions", [])
              if len(q.get("options", [])) == 4 and q.get("answer_index") in range(4)]
        if not qs:
            st.error("Couldn't build a valid quiz. Try again.")
            return
        st.session_state.quiz = qs
        st.session_state.quiz_submitted = False
        st.session_state.quiz_topic = topic or "your notes"

    qs = st.session_state.get("quiz")
    if not qs:
        return

    st.subheader(f"Quiz: {st.session_state.quiz_topic}")
    submitted = st.session_state.get("quiz_submitted", False)
    with st.form("quiz_form"):
        for i, q in enumerate(qs):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.radio("Your answer", q["options"], key=f"q_{i}", index=None,
                     label_visibility="collapsed", disabled=submitted)
        if st.form_submit_button("Submit answers", disabled=submitted):
            st.session_state.quiz_submitted = True
            st.rerun()

    if submitted:
        score = 0
        for i, q in enumerate(qs):
            chosen = st.session_state.get(f"q_{i}")
            correct = q["options"][q["answer_index"]]
            ok = chosen == correct
            score += ok
            with st.expander(f"{'Correct' if ok else 'Wrong'} - Q{i + 1}: {q['question']}", expanded=not ok):
                st.write(f"Your answer: {chosen or '— (skipped)'}")
                st.write(f"Correct answer: **{correct}**")
                st.info(q.get("explanation", ""))
        pct = score / len(qs) * 100
        st.metric("Score", f"{score}/{len(qs)}", f"{pct:.0f}%")
        if pct == 100:
            st.success("Perfect score!")
        if st.button("New quiz"):
            for k in list(st.session_state):
                if k.startswith("q_") or k.startswith("quiz"):
                    del st.session_state[k]
            st.rerun()


# ══════════════════════════════════════════════════════════════
# 5. PRODUCT RECOMMENDATION SYSTEM
# ══════════════════════════════════════════════════════════════
SAMPLE_CATALOG = [
    {"id": 1, "name": "Redmi Note 13 Pro", "category": "Smartphone", "price": 24999, "features": "200MP camera, AMOLED 120Hz, 5100mAh, 67W charging"},
    {"id": 2, "name": "Samsung Galaxy A55", "category": "Smartphone", "price": 39999, "features": "IP67, AMOLED, 4 years OS updates, 50MP OIS"},
    {"id": 3, "name": "iPhone 15", "category": "Smartphone", "price": 69900, "features": "A16 chip, USB-C, 48MP camera, iOS ecosystem"},
    {"id": 4, "name": "Lenovo IdeaPad Slim 3", "category": "Laptop", "price": 45990, "features": "Ryzen 5 7520U, 16GB RAM, 512GB SSD, 1.6kg"},
    {"id": 5, "name": "ASUS TUF Gaming F15", "category": "Laptop", "price": 72990, "features": "i5-12500H, RTX 3050, 144Hz, 16GB RAM"},
    {"id": 6, "name": "MacBook Air M2", "category": "Laptop", "price": 99900, "features": "Apple M2, 18h battery, fanless, 13.6\" Liquid Retina"},
    {"id": 7, "name": "boAt Airdopes 141", "category": "Earbuds", "price": 1299, "features": "42h playback, ENx mic, low latency mode"},
    {"id": 8, "name": "OnePlus Buds 3", "category": "Earbuds", "price": 5499, "features": "49dB ANC, dual drivers, 44h battery"},
    {"id": 9, "name": "Sony WH-1000XM5", "category": "Headphones", "price": 29990, "features": "Industry-leading ANC, 30h battery, multipoint"},
    {"id": 10, "name": "Amazfit Bip 5", "category": "Smartwatch", "price": 6999, "features": "1.91\" display, GPS, 10-day battery, Alexa"},
    {"id": 11, "name": "Kindle Paperwhite", "category": "E-reader", "price": 14999, "features": "6.8\" glare-free, waterproof, weeks of battery"},
    {"id": 12, "name": "Logitech MX Master 3S", "category": "Accessory", "price": 9995, "features": "8K DPI, quiet clicks, multi-device, ergonomic"},
]


def product_recommendations():
    st.header("AI Product Recommendation System")
    with st.expander("Product catalog", expanded=False):
        up = st.file_uploader("Upload your own catalog (CSV with name, category, price, features)",
                              type=["csv"])
        if up:
            import csv, io
            catalog = list(csv.DictReader(io.StringIO(up.read().decode("utf-8", errors="ignore"))))
            for i, p in enumerate(catalog, 1):
                p.setdefault("id", i)
        else:
            catalog = SAMPLE_CATALOG
        st.dataframe(catalog, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    needs = c1.text_area("What are you looking for?", height=120,
                         placeholder="I'm a CS student, need something for coding and light gaming, "
                                     "must last a full day on battery.")
    budget = c2.slider("Budget (₹)", 1000, 150000, (10000, 80000), step=1000)
    categories = sorted({str(p.get("category", "")) for p in catalog})
    cat_filter = c2.multiselect("Categories (optional)", categories)
    priorities = c2.multiselect("Priorities", ["Price", "Performance", "Battery", "Camera",
                                               "Portability", "Brand", "Build quality"])
    top_k = c2.number_input("Number of recommendations", 1, 5, 3)

    if st.button("Recommend", type="primary", disabled=not needs.strip()):
        # Pre-filter by budget & category to keep prompts small
        def price_of(p):
            try:
                return float(p.get("price", 0))
            except (TypeError, ValueError):
                return 0
        pool = [p for p in catalog
                if budget[0] <= price_of(p) <= budget[1]
                and (not cat_filter or str(p.get("category")) in cat_filter)]
        if not pool:
            st.warning("No products match that budget/category. Widen the filters.")
            return

        data = chat_json(
            "You are a helpful, honest shopping assistant. Recommend ONLY products from the catalog given.",
            f"Customer needs: {needs}\nPriorities: {', '.join(priorities) or 'none stated'}\n"
            f"Budget: ₹{budget[0]}–₹{budget[1]}\n\nCatalog (JSON):\n{json.dumps(pool)[:10000]}\n\n"
            f"Pick the top {top_k}. Return "
            '{"recommendations": [{"id": <catalog id>, "name": str, "match_score": 0-100, '
            '"why": str, "tradeoffs": str}], "advice": str}',
        )
        recs = data.get("recommendations", [])
        valid_names = {str(p.get("name")) for p in pool}
        for r in recs:
            if r.get("name") not in valid_names:
                continue  # guard against hallucinated products
            prod = next(p for p in pool if str(p.get("name")) == r["name"])
            with st.container(border=True):
                a, b = st.columns([3, 1])
                a.subheader(r["name"])
                a.caption(f"{prod.get('category')} · {prod.get('features')}")
                b.metric("Price", f"₹{price_of(prod):,.0f}")
                b.progress(min(int(r.get("match_score", 0)), 100) / 100,
                           text=f"Match {r.get('match_score')}%")
                st.markdown(f"**Why:** {r.get('why')}")
                st.markdown(f"**Trade-offs:** {r.get('tradeoffs')}")
        if data.get("advice"):
            st.info(data["advice"])


# ══════════════════════════════════════════════════════════════
# 6. INTERVIEW PREPARATION ASSISTANT
# ══════════════════════════════════════════════════════════════
def interview_prep():
    st.header("AI Interview Preparation Assistant")
    c1, c2, c3 = st.columns(3)
    role = c1.text_input("Target role", "Software Engineer (Fresher)")
    company = c2.text_input("Company (optional)", placeholder="Google, TCS, a startup…")
    level = c3.selectbox("Experience", ["Fresher / Intern", "1–3 years", "3–6 years", "Senior"])

    tab1, tab2, tab3 = st.tabs(["Question Bank", "Mock Interview", "Resume → Questions"])

    # --- Question bank
    with tab1:
        q_type = st.multiselect("Question types",
                                ["Technical", "DSA / Coding", "System Design", "Behavioral (STAR)", "HR"],
                                default=["Technical", "Behavioral (STAR)"])
        n = st.slider("How many", 3, 15, 6)
        if st.button("Generate questions", type="primary"):
            st.write_stream(stream_chat([
                {"role": "system", "content": "You are an experienced technical interviewer and career coach."},
                {"role": "user", "content":
                    f"Generate {n} interview questions for a {level} {role}"
                    f"{' at ' + company if company else ''}. Types: {', '.join(q_type)}.\n"
                    "For each: the question, what the interviewer is testing, and a concise model answer "
                    "(use STAR for behavioral). Format in markdown with numbered headings."},
            ], max_tokens=4096))

    # --- Mock interview with feedback per answer
    with tab2:
        if "mock" not in st.session_state:
            st.session_state.mock = []
        cA, cB = st.columns([1, 1])
        start = cA.button("Start / restart mock interview", type="primary")
        end = cB.button("End & get final feedback", disabled=len(st.session_state.mock) < 3)

        system = (
            f"You are interviewing a candidate for a {level} {role} role"
            f"{' at ' + company if company else ''}. Ask ONE question at a time. "
            "After each candidate answer: give brief feedback (strengths, improvements, score /10), "
            "then ask the next question. Mix technical and behavioral. Stay in character."
        )
        if start:
            st.session_state.mock = []
            first = chat([{"role": "system", "content": system},
                          {"role": "user", "content": "Start the interview: greet me briefly and ask the first question."}],
                         max_tokens=800)
            st.session_state.mock.append({"role": "assistant", "content": first})

        for m in st.session_state.mock:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        if end:
            transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in st.session_state.mock)
            st.subheader("Final Feedback")
            st.write_stream(stream_chat([
                {"role": "system", "content": "You are a hiring manager writing interview feedback."},
                {"role": "user", "content":
                    f"Transcript:\n{transcript[:12000]}\n\nGive: overall score /10, hire recommendation, "
                    "top 3 strengths, top 3 areas to improve, and a 1-week practice plan."},
            ]))
        elif st.session_state.mock:
            if ans := st.chat_input("Your answer…"):
                st.session_state.mock.append({"role": "user", "content": ans})
                with st.chat_message("user"):
                    st.markdown(ans)
                with st.chat_message("assistant"):
                    reply = st.write_stream(stream_chat(
                        [{"role": "system", "content": system}] + st.session_state.mock[-16:],
                        max_tokens=700))
                st.session_state.mock.append({"role": "assistant", "content": reply})
        else:
            st.info("Click **Start** to begin. Answer in the chat box; you'll get feedback after each answer.")

    # --- Resume-based questions
    with tab3:
        resume = st.text_area("Paste your resume text", height=220)
        if st.button("Analyze resume", type="primary", disabled=not resume.strip()):
            st.write_stream(stream_chat([
                {"role": "system", "content": "You are a strict but helpful technical recruiter."},
                {"role": "user", "content":
                    f"Role: {role} ({level}).\nResume:\n{resume[:10000]}\n\n"
                    "1) List 8 questions an interviewer would likely ask about THIS resume (projects, skills, gaps). "
                    "2) Flag weak or vague points and how to strengthen them. "
                    "3) Give an ATS-fit score /100 for the role with missing keywords."},
            ], max_tokens=3000))


# ──────────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────────
PAGES = {
    "Health Checker & Smart Response": health_checker,
    "Customer Support Assistant": customer_support,
    "Code Review Assistant": code_review,
    "Quiz Generator": quiz_generator,
    "Product Recommendations": product_recommendations,
    "Interview Preparation": interview_prep,
}
PAGES[tool]()
st.caption(f"Powered by Groq · model: `{model}`")
