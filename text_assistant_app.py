"""
AI Text Assistant (Streamlit) using Groq free tier.

Tabs: Ask a question | Summarize | Generate content | Correct grammar | Charts | Debug
Default model: openai/gpt-oss-20b

Run:  python -m streamlit run text_assistant_app.py
Key:  .streamlit/secrets.toml (GROQ_API_KEY = "gsk_..."), env var GROQ_API_KEY,
      or paste it in the sidebar.

Notes on length control:
  - Groq has no "min tokens" or "max words" parameter. Min/max length (in words) is sent to
    the model as an instruction, and max tokens is set as a hard cap derived from max words.
  - With "auto-adjust" on, the app checks the word count and asks the model to expand or
    shorten (up to 2 retries) if the result is outside your range.
"""

import io
import json
import os
import re
import time
import traceback
from collections import Counter
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(page_title="AI Text Assistant", layout="wide")

MODELS = {
    "openai/gpt-oss-20b": "GPT-OSS 20B (default)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B",
    "llama-3.1-8b-instant": "Llama 3.1 8B (fastest)",
    "openai/gpt-oss-120b": "GPT-OSS 120B",
}

# GPT-OSS models spend part of max_tokens on hidden reasoning, so leave headroom for it.
REASONING_HEADROOM = {"low": 800, "medium": 2000, "high": 4000}
MAX_TOKEN_CAP = 6000  # keeps a single request inside free-tier per-minute limits

STOPWORDS = set(
    "a an the and or but if then else of to in on at by for with from as is are was were be been "
    "being it its this that these those i you he she we they them his her our your their my me us "
    "not no do does did have has had will would can could should may might must about into over "
    "than so such very also just more most other some any each which who whom what when where why "
    "how all both few many much own same too up down out off again further once here there only "
    "while during before after above below between through".split()
)

# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------
st.session_state.setdefault("debug_log", [])
st.session_state.setdefault("results", {})
st.session_state.setdefault("chart_df", None)


def get_api_key():
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.title("AI Text Assistant")
    api_key = get_api_key() or st.text_input(
        "Groq API key", type="password", help="Free key at console.groq.com/keys"
    )
    model = st.selectbox("Model", list(MODELS), format_func=lambda m: MODELS[m])
    reasoning_effort = st.selectbox(
        "Reasoning effort (GPT-OSS only)", ["low", "medium", "high"], index=0,
        help="Lower is faster and uses fewer tokens. Ignored by Llama models.",
    )
    debug_mode = st.toggle("Debug mode", value=False,
                           help="Show request/response details under every result.")
    st.caption("If you hit a rate-limit (429) error, wait a minute or switch to Llama 3.1 8B.")

st.title("AI Text Assistant")

if not api_key:
    st.info("Enter your Groq API key in the sidebar to get started.")
    st.stop()

client = Groq(api_key=api_key)


# --------------------------------------------------------------------------------------
# Core helpers
# --------------------------------------------------------------------------------------
def count_words(text):
    return len(re.findall(r"\b\w+\b", text or ""))


def is_oss():
    return model.startswith("openai/gpt-oss")


def compute_max_tokens(cfg, base_tokens=None):
    if cfg.get("max_words"):
        base = int(cfg["max_words"] * 1.6) + 50
    elif base_tokens:
        base = base_tokens
    else:
        base = 1500
    headroom = REASONING_HEADROOM[reasoning_effort] if is_oss() else 0
    return min(base + headroom, MAX_TOKEN_CAP)


def hint_for(rec):
    code = rec.get("status_code")
    err = (rec.get("error") or "").lower()
    if code == 401 or "invalid api key" in err:
        return "The API key is invalid or expired. Create a new one at console.groq.com/keys."
    if code == 429 or "rate limit" in err:
        return "Rate limit reached. Wait a minute, or switch to Llama 3.1 8B, which has higher free limits."
    if code == 413 or "too large" in err or "reduce your message" in err:
        return "The request is too large for this model's limit. Use shorter input or lower max length."
    if code == 400:
        return "Bad request. Check the model name and settings, and try lowering max length."
    if code == 404:
        return "Model not found for this key. Pick another model in the sidebar."
    return None


def call_groq(messages, temperature, max_tokens, json_mode=False):
    """One API call. Never raises; returns a record with everything useful for debugging."""
    kwargs = dict(model=model, messages=messages, temperature=temperature,
                  max_completion_tokens=max_tokens)
    if is_oss():
        kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    rec = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort if is_oss() else None,
        "json_mode": json_mode,
    }
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
        latency = (time.perf_counter() - t0) * 1000
        choice = resp.choices[0]
        msg = choice.message
        usage = resp.usage
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        rec.update(
            latency_ms=round(latency),
            finish_reason=choice.finish_reason,
            text=(msg.content or "").strip(),
            reasoning=(getattr(msg, "reasoning", None) or "").strip(),
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=completion_tokens,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
            tokens_per_sec=round(completion_tokens / (latency / 1000)) if completion_tokens and latency else None,
        )
        try:
            rec["raw"] = json.loads(resp.model_dump_json())
        except Exception:
            pass
    except Exception as e:
        rec.update(
            latency_ms=round((time.perf_counter() - t0) * 1000),
            error=f"{type(e).__name__}: {e}",
            traceback=traceback.format_exc(),
            status_code=getattr(e, "status_code", None),
        )
    return rec


def log_call(rec):
    log = st.session_state.debug_log
    log.append(rec)
    del log[:-30]  # keep the last 30 calls


def generate(tab, system, user, cfg, base_tokens=None, json_mode=False, meta=None):
    """Generate text with optional min/max length enforcement and a retry loop."""
    min_w, max_w = cfg.get("min_words", 0), cfg.get("max_words", 0)
    if min_w and max_w:
        system += f"\nTarget length: between {min_w} and {max_w} words."
    elif max_w:
        system += f"\nKeep the response under {max_w} words."
    elif min_w:
        system += f"\nWrite at least {min_w} words."

    max_tokens = compute_max_tokens(cfg, base_tokens)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    max_attempts = 3 if cfg.get("auto") and (min_w or max_w) else 1
    attempts, warnings = [], []

    for attempt in range(1, max_attempts + 1):
        rec = call_groq(messages, cfg["temperature"], max_tokens, json_mode)
        rec.update(tab=tab, attempt=attempt, messages=messages,
                   words=count_words(rec.get("text", "")))
        log_call(rec)
        attempts.append(rec)
        if rec.get("error") or not rec.get("text"):
            break
        wc = rec["words"]
        if attempt < max_attempts:
            if min_w and wc < min_w:
                fix = f"That was {wc} words. Rewrite it to be at least {min_w} words"
            elif max_w and wc > max_w:
                fix = f"That was {wc} words. Rewrite it to be at most {max_w} words"
            else:
                break
            if min_w and max_w:
                fix += f" and no more than {max_w}."
            else:
                fix += "."
            messages = messages + [{"role": "assistant", "content": rec["text"]},
                                   {"role": "user", "content": fix}]
            continue
        break

    good = [a for a in attempts if a.get("text") and not a.get("error")]
    final = good[-1] if good else attempts[-1]
    if attempts[-1].get("error") and good:
        warnings.append("A retry failed, so the previous attempt is shown.")

    if final.get("finish_reason") == "length":
        warnings.append(
            "The output was cut off at the token limit. GPT-OSS models use part of the budget for "
            "reasoning, so raise Max words or set Reasoning effort to low."
        )
    if not final.get("error") and not final.get("text"):
        warnings.append(
            "The model returned an empty response. This usually means the reasoning used up all "
            "tokens. Raise Max words or lower Reasoning effort."
        )
    if final.get("text") and not json_mode:
        wc = final["words"]
        if min_w and wc < min_w:
            warnings.append(f"Result is {wc} words, below your minimum of {min_w}.")
        if max_w and wc > max_w:
            warnings.append(f"Result is {wc} words, above your maximum of {max_w}.")

    return {
        "text": final.get("text", ""),
        "error": final.get("error"),
        "hint": hint_for(final) if final.get("error") else None,
        "words": final.get("words", 0),
        "attempts": attempts,
        "warnings": warnings,
        "meta": meta or {},
    }


def gen_controls(key, length=True, min_default=0, max_default=300, temp_default=0.5):
    """Per-prompt settings: temperature, min words, max words, auto-adjust."""
    cfg = {"temperature": temp_default, "min_words": 0, "max_words": 0, "auto": False}
    with st.expander("Generation settings", expanded=True):
        cols = st.columns(3 if length else 1)
        cfg["temperature"] = cols[0].slider(
            "Temperature", 0.0, 1.5, temp_default, 0.05, key=f"{key}_temp",
            help="Lower is more focused and repeatable. Higher is more creative.")
        if length:
            cfg["min_words"] = int(cols[1].number_input(
                "Min words (0 = none)", 0, 5000, min_default, step=10, key=f"{key}_min"))
            cfg["max_words"] = int(cols[2].number_input(
                "Max words (0 = none)", 0, 3000, max_default, step=10, key=f"{key}_max"))
            cfg["auto"] = st.checkbox(
                "Auto-adjust if the length is outside the range (up to 2 retries)",
                value=True, key=f"{key}_auto")
    if cfg["min_words"] and cfg["max_words"] and cfg["min_words"] > cfg["max_words"]:
        st.error("Min words must not be greater than Max words.")
        cfg["invalid"] = True
    return cfg


def run(key, tab, system, user, cfg, **kw):
    if cfg.get("invalid"):
        return
    with st.spinner("Generating..."):
        st.session_state.results[key] = generate(tab, system, user, cfg, **kw)


def render_result(key):
    res = st.session_state.results.get(key)
    if not res:
        return
    if res.get("error"):
        st.error(res["error"])
        if res.get("hint"):
            st.info(res["hint"])
    else:
        if res["text"]:
            st.markdown(res["text"])
        last = res["attempts"][-1]
        parts = [f"{res['words']} words"]
        if last.get("latency_ms") is not None:
            parts.append(f"{last['latency_ms']} ms")
        if last.get("total_tokens"):
            parts.append(f"{last['total_tokens']} tokens")
        parts.append(f"{len(res['attempts'])} attempt(s)")
        st.caption(" | ".join(parts))
        if res["text"]:
            with st.expander("Copy as plain text"):
                st.code(res["text"], language=None)
    for w in res.get("warnings", []):
        st.warning(w)
    if debug_mode:
        with st.expander("Debug details", expanded=bool(res.get("error"))):
            for a in res["attempts"]:
                st.markdown(f"**Attempt {a['attempt']}**")
                summary = {k: a.get(k) for k in [
                    "model", "temperature", "max_tokens", "reasoning_effort", "finish_reason",
                    "latency_ms", "prompt_tokens", "completion_tokens", "total_tokens",
                    "tokens_per_sec", "words", "error", "status_code"]}
                st.json(summary, expanded=False)
                if a.get("reasoning"):
                    st.text_area("Model reasoning", a["reasoning"], height=120,
                                 key=f"reason_{id(a)}")
                st.markdown("Request messages")
                st.json(a.get("messages", []), expanded=False)
                if a.get("traceback"):
                    st.code(a["traceback"], language="text")


# --------------------------------------------------------------------------------------
# Chart helpers
# --------------------------------------------------------------------------------------
def clean_df(df):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
            non_empty = df[c].dropna().shape[0]
            if non_empty and conv.notna().sum() >= 0.8 * non_empty:
                df[c] = conv
    return df


def keyword_table(text, top=10):
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'-]+", text)]
    words = [w for w in words if len(w) > 2 and w not in STOPWORDS]
    return pd.DataFrame(Counter(words).most_common(top), columns=["word", "count"])


def draw_chart(df, kind, x, ys):
    plot = df[[x] + [y for y in ys if y != x]].copy()
    plot.columns = [re.sub(r"[.\[\]:]", "_", str(c)) for c in plot.columns]
    x_col = plot.columns[0]
    y_cols = list(plot.columns[1:])
    if pd.api.types.is_numeric_dtype(plot[x_col]):
        x_type = "quantitative"
    elif pd.api.types.is_datetime64_any_dtype(plot[x_col]):
        x_type = "temporal"
    else:
        x_type = "nominal"

    if kind == "Pie":
        chart = alt.Chart(plot).mark_arc().encode(
            theta=alt.Theta(field=y_cols[0], type="quantitative"),
            color=alt.Color(field=x_col, type="nominal"),
            tooltip=[x_col, y_cols[0]],
        )
        return st.altair_chart(chart, use_container_width=True)

    long = plot.melt(id_vars=x_col, value_vars=y_cols, var_name="series", value_name="value")
    base = alt.Chart(long).encode(
        x=alt.X(field=x_col, type=x_type, sort=None if x_type == "nominal" else "ascending"),
        y=alt.Y(field="value", type="quantitative"),
        color=alt.Color(field="series", type="nominal"),
        tooltip=[x_col, "series", "value"],
    )
    if kind == "Bar":
        chart = base.mark_bar()
    elif kind == "Line":
        chart = base.mark_line(point=True).interactive()
    elif kind == "Area":
        chart = base.mark_area(opacity=0.6).interactive()
    else:
        chart = base.mark_circle(size=70).interactive()
    st.altair_chart(chart, use_container_width=True)


# --------------------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------------------
tab_ask, tab_sum, tab_gen, tab_fix, tab_chart, tab_debug = st.tabs(
    ["Ask a question", "Summarize", "Generate content", "Correct grammar", "Charts", "Debug"]
)

# 1. Ask a question ---------------------------------------------------------------------
with tab_ask:
    question = st.text_area("Your question", height=120, key="ask_q",
                            placeholder="What is the difference between TCP and UDP?")
    cfg = gen_controls("ask", min_default=0, max_default=300, temp_default=0.5)
    if st.button("Ask", type="primary", disabled=not question.strip()):
        run("ask", "ask",
            "You are a helpful assistant. Answer clearly and accurately. If you are unsure, say so.",
            question, cfg)
    render_result("ask")

# 2. Summarize (with text insights chart) -----------------------------------------------
with tab_sum:
    text = st.text_area("Text to summarize", height=250, key="sum_text")
    style = st.radio("Style", ["Short paragraph", "Bullet points"], horizontal=True)
    cfg = gen_controls("sum", min_default=30, max_default=150, temp_default=0.3)
    if st.button("Summarize", type="primary", disabled=not text.strip()):
        style_text = ("as concise bullet points" if style == "Bullet points"
                      else "as one short paragraph")
        run("sum", "summarize",
            f"You summarize text faithfully. Summarize {style_text}. "
            "Do not add information that is not in the text.",
            text[:15000], cfg, meta={"orig_words": count_words(text)})
    render_result("sum")

    res = st.session_state.results.get("sum")
    if res and res.get("text") and res["meta"].get("orig_words"):
        orig = res["meta"]["orig_words"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Original words", orig)
        c2.metric("Summary words", res["words"])
        c3.metric("Reduction", f"{(1 - res['words'] / orig) * 100:.0f}%")

    if text.strip():
        st.subheader("Text insights")
        words_total = count_words(text)
        unique = len({w.lower() for w in re.findall(r"\b\w+\b", text)})
        m1, m2, m3 = st.columns(3)
        m1.metric("Words", words_total)
        m2.metric("Unique words", unique)
        m3.metric("Reading time", f"{max(1, round(words_total / 200))} min")
        kw = keyword_table(text)
        if not kw.empty:
            st.caption("Top keywords in the original text")
            st.altair_chart(
                alt.Chart(kw).mark_bar().encode(
                    x=alt.X(field="count", type="quantitative"),
                    y=alt.Y(field="word", type="nominal", sort="-x"),
                    tooltip=["word", "count"],
                ), use_container_width=True)

# 3. Generate content -------------------------------------------------------------------
with tab_gen:
    topic = st.text_area("What should I write about?", height=120, key="gen_topic",
                         placeholder="Request for a leave of absence for two days")
    c1, c2 = st.columns(2)
    kind = c1.selectbox("Type", ["Paragraph", "Email", "Essay", "Blog post", "Story",
                                 "Social media post", "Cover letter"])
    tone = c2.selectbox("Tone", ["Neutral", "Formal", "Friendly", "Persuasive", "Humorous"])
    cfg = gen_controls("gen", min_default=100, max_default=400, temp_default=0.8)
    if st.button("Generate", type="primary", disabled=not topic.strip()):
        run("gen", "generate",
            f"You are a skilled writer. Write a {kind.lower()} in a {tone.lower()} tone.",
            topic, cfg)
    render_result("gen")

# 4. Correct grammar --------------------------------------------------------------------
with tab_fix:
    raw = st.text_area("Text to correct", height=250, key="fix_text")
    show_changes = st.checkbox("List the changes made", value=True)
    cfg = gen_controls("fix", length=False, temp_default=0.2)
    st.caption("Length limits are not used here, since corrected text should stay about the same "
               "length as the original.")
    if st.button("Correct", type="primary", disabled=not raw.strip()):
        extra = (" Then add a short list titled 'Changes made'." if show_changes
                 else " Output only the corrected text.")
        run("fix", "grammar",
            "You are a proofreader. Correct spelling, grammar and punctuation without changing "
            "the meaning or tone. Output the corrected text first." + extra,
            raw[:15000], cfg, base_tokens=int(count_words(raw) * 2.5) + 300)
    render_result("fix")

# 5. Charts -----------------------------------------------------------------------------
with tab_chart:
    st.write("Load data, edit it if needed, then pick a chart. You can also let the AI pull "
             "numbers out of plain text.")
    source = st.radio("Data source", ["Upload CSV", "Paste CSV / table", "Extract from text (AI)",
                                      "Sample data"], horizontal=True)

    if source == "Upload CSV":
        up = st.file_uploader("CSV file", type=["csv"])
        if st.button("Load file", disabled=up is None):
            try:
                st.session_state.chart_df = clean_df(pd.read_csv(up))
            except Exception as e:
                st.error(f"Could not read the file: {e}")

    elif source == "Paste CSV / table":
        pasted = st.text_area("Paste data (first row = column names; comma, tab or semicolon separated)",
                              height=160, placeholder="Month,Sales,Profit\nJan,120,30\nFeb,150,45")
        if st.button("Load pasted data", disabled=not pasted.strip()):
            try:
                st.session_state.chart_df = clean_df(
                    pd.read_csv(io.StringIO(pasted.strip()), sep=None, engine="python"))
            except Exception as e:
                st.error(f"Could not parse the data: {e}")

    elif source == "Extract from text (AI)":
        src_text = st.text_area(
            "Text containing numbers", height=160,
            placeholder="Q1 revenue was 120k, Q2 reached 150k, Q3 dipped to 135k and Q4 hit 180k.")
        temp = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="extract_temp")
        if st.button("Extract data", type="primary", disabled=not src_text.strip()):
            with st.spinner("Extracting..."):
                res = generate(
                    "chart-extract",
                    "Extract numeric data from the text that is suitable for charting. Return JSON "
                    'only, in the form {"title": "...", "columns": ["Label", "Value"], '
                    '"rows": [["A", 1], ["B", 2]]}. The first column is a text label; the other '
                    "columns are plain numbers (no units or commas). Use only numbers that appear "
                    "in the text.",
                    src_text[:8000],
                    {"temperature": temp, "min_words": 0, "max_words": 0, "auto": False},
                    base_tokens=2500, json_mode=True)
            if res.get("error"):
                st.error(res["error"])
                if res.get("hint"):
                    st.info(res["hint"])
            else:
                try:
                    data = json.loads(res["text"])
                    st.session_state.chart_df = clean_df(
                        pd.DataFrame(data["rows"], columns=data["columns"]))
                    st.session_state.chart_title = data.get("title", "")
                except Exception as e:
                    st.error(f"The model's output could not be turned into a table: {e}")
                    for w in res.get("warnings", []):
                        st.warning(w)
                    if debug_mode:
                        st.code(res.get("text", ""), language="json")

    else:
        if st.button("Load sample data"):
            st.session_state.chart_df = pd.DataFrame({
                "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
                "Sales": [120, 150, 135, 180, 210, 190],
                "Profit": [30, 45, 38, 60, 75, 62],
            })

    if st.session_state.chart_df is not None:
        if st.session_state.get("chart_title"):
            st.subheader(st.session_state.chart_title)
        st.caption("Edit values or add rows here. The chart updates automatically.")
        edited = clean_df(st.data_editor(st.session_state.chart_df, num_rows="dynamic",
                                         use_container_width=True, key="chart_editor"))
        numeric_cols = list(edited.select_dtypes("number").columns)
        all_cols = list(edited.columns)

        c1, c2, c3 = st.columns(3)
        kind = c1.selectbox("Chart type", ["Bar", "Line", "Area", "Scatter", "Pie"])
        x_col = c2.selectbox("X axis (labels)", all_cols)
        y_options = [c for c in numeric_cols if c != x_col]
        y_cols = c3.multiselect("Y axis (numbers)", y_options, default=y_options[:1])
        if kind == "Pie" and len(y_cols) > 1:
            st.caption("Pie charts use only the first selected Y column.")

        if y_cols and len(edited.dropna(subset=[x_col])) > 0:
            draw_chart(edited.dropna(subset=[x_col]), kind, x_col, y_cols)
            st.download_button("Download data as CSV", edited.to_csv(index=False),
                               file_name="chart_data.csv", mime="text/csv")
        else:
            st.warning("Pick at least one numeric Y column. If your numbers show as text, "
                       "check for units or symbols in the cells.")

        st.subheader("AI insights")
        cfg = gen_controls("chart", min_default=0, max_default=250, temp_default=0.3)
        if st.button("Explain this data", type="primary"):
            run("chart_ai", "chart-insights",
                "You are a data analyst. Describe the key trends, highest and lowest values, and "
                "anything unusual in the data. Use only the numbers given and do not invent any.",
                edited.head(100).to_csv(index=False), cfg)
        render_result("chart_ai")

# 6. Debug ------------------------------------------------------------------------------
with tab_debug:
    st.write("Every API call made in this session is logged here (last 30). "
             "Your API key is never stored in the log.")

    if st.button("Test connection"):
        rec = call_groq([{"role": "user", "content": "Reply with exactly: OK"}], 0, 256 + (
            REASONING_HEADROOM[reasoning_effort] if is_oss() else 0))
        rec.update(tab="connection-test", attempt=1, words=count_words(rec.get("text", "")))
        log_call(rec)
        if rec.get("error"):
            st.error(rec["error"])
            if hint_for(rec):
                st.info(hint_for(rec))
        else:
            st.success(f"Connected. Model replied \"{rec['text']}\" in {rec['latency_ms']} ms "
                       f"(finish reason: {rec['finish_reason']}).")

    log = st.session_state.debug_log
    if not log:
        st.info("No calls yet. Use any tab, then come back here.")
    else:
        cols = ["time", "tab", "attempt", "model", "temperature", "max_tokens", "latency_ms",
                "finish_reason", "prompt_tokens", "completion_tokens", "tokens_per_sec", "words",
                "error"]
        table = pd.DataFrame([{c: r.get(c) for c in cols} for r in log])
        st.dataframe(table, use_container_width=True, hide_index=True)

        ok = table[table["error"].isna()]
        if not ok.empty:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Calls", len(table))
            k2.metric("Errors", int(table["error"].notna().sum()))
            k3.metric("Avg latency", f"{ok['latency_ms'].mean():.0f} ms")
            k4.metric("Avg tokens/sec", f"{ok['tokens_per_sec'].dropna().mean():.0f}"
                      if ok["tokens_per_sec"].notna().any() else "n/a")
            chart_df = ok.reset_index().rename(columns={"index": "call"})
            st.caption("Latency per call (ms)")
            st.altair_chart(
                alt.Chart(chart_df).mark_bar().encode(
                    x=alt.X(field="call", type="ordinal", title="Call #"),
                    y=alt.Y(field="latency_ms", type="quantitative", title="ms"),
                    color=alt.Color(field="model", type="nominal"),
                    tooltip=["tab", "model", "latency_ms", "completion_tokens"],
                ), use_container_width=True)

        labels = [f"#{i}  {r['time']}  {r.get('tab')}  attempt {r.get('attempt')}"
                  for i, r in enumerate(log)]
        pick = st.selectbox("Inspect a call", range(len(log)), index=len(log) - 1,
                            format_func=lambda i: labels[i])
        sel = log[pick]
        if sel.get("error"):
            st.error(sel["error"])
            if hint_for(sel):
                st.info(hint_for(sel))
            if sel.get("traceback"):
                st.code(sel["traceback"], language="text")
        st.markdown("**Request messages**")
        st.json(sel.get("messages", []), expanded=False)
        st.markdown("**Response text**")
        st.code(sel.get("text", "") or "(empty)", language=None)
        if sel.get("reasoning"):
            st.markdown("**Model reasoning**")
            st.code(sel["reasoning"], language=None)
        if sel.get("raw"):
            st.markdown("**Raw API response**")
            st.json(sel["raw"], expanded=False)

        d1, d2 = st.columns(2)
        d1.download_button("Download log as JSON", json.dumps(log, indent=2, default=str),
                           file_name="debug_log.json", mime="application/json")
        if d2.button("Clear log"):
            st.session_state.debug_log = []
            st.rerun()

st.caption(f"Powered by Groq - model: {model}")