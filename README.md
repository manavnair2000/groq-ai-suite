# Groq AI Suite (Streamlit)

Six AI tools in one Streamlit app, running on Groq's free tier. Default model: `openai/gpt-oss-20b`.

| Tool | What it does |
|---|---|
| Health Checker & Smart Response | Pings every free model (status, latency, tokens/sec), diagnoses pasted logs, writes replies in a tone you pick |
| Customer Support Assistant | Chatbot that answers only from your knowledge base, plus sentiment, intent and an escalate-to-human flag |
| Code Review Assistant | Reviews by severity, can return fixed code or explain the code; accepts a pasted or uploaded file |
| Quiz Generator | Multiple-choice quiz from a topic or your notes, with scoring and explanations |
| Product Recommendations | Ranks products from a catalog (sample or your CSV) by needs and budget, skipping any product not in the catalog |
| Interview Preparation | Question bank, mock interview with feedback after each answer, resume analysis |

## Setup

```bash
pip install -r requirements.txt
```

Get a free API key at https://console.groq.com/keys (no credit card). Provide it in one of these ways:

- `.streamlit/secrets.toml` with `GROQ_API_KEY = "gsk_..."`
- Environment variable: `export GROQ_API_KEY=gsk_...` (Windows: `set GROQ_API_KEY=gsk_...`)
- Paste it in the sidebar when the app opens

```bash
python -m streamlit run app.py
```

## Models (production models on Groq's free tier)

- `openai/gpt-oss-20b`: default, fast reasoning model
- `llama-3.3-70b-versatile`: strong general quality
- `llama-3.1-8b-instant`: fastest, most generous daily limits (switch to it if you hit 429 errors)
- `openai/gpt-oss-120b`: strongest reasoning

Free-tier limits are set per model. Your exact limits are at https://console.groq.com/settings/limits.

## Deploy free

Add `.streamlit/secrets.toml` to `.gitignore`, push to GitHub, open https://share.streamlit.io, choose `app.py`, and add `GROQ_API_KEY` under Secrets.
