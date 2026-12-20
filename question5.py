import streamlit as st
import groq
from groq import Groq
import os

client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))

st.title("Smart AI Assistant")

prompts = {
    "Ask a Question": "You are a helpful assistant. Answer the question clearly in simple language and give an example if needed.",
    "Summarize Text": "You are a summarizer. Summarize the given text in 3 to 5 short bullet points.",
    "Generate Content": "You are a content writer. Write clear, well-structured content on the given topic with a heading and short paragraphs.",
    "Correct Grammar": "You are a grammar expert. Correct the grammar and spelling of the given text. Return the corrected text first, then list the changes made."
}

if "chat" not in st.session_state:
    st.session_state.chat = []

option = st.selectbox("Choose a task", list(prompts.keys()))
user_text = st.text_area("Enter your text")

if st.button("Submit"):
    if user_text.strip() == "":
        st.warning("Please enter some text before submitting.")
    elif len(user_text.strip()) < 5:
        st.warning("Input is too short.")
    else:
        try:
            with st.spinner("Generating answer..."):
                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {"role": "system", "content": prompts[option]},
                        {"role": "user", "content": user_text}
                    ],
                    max_tokens=500,
                    temperature=0.5
                )
            answer = response.choices[0].message.content
            st.session_state.chat.append((option, user_text, answer))
        except groq.AuthenticationError:
            st.error("Invalid API key. Please check your key.")
        except groq.APIConnectionError:
            st.error("Cannot connect to the server. Check your internet connection.")
        except groq.RateLimitError:
            st.error("Too many requests. Please wait and try again.")
        except groq.APIStatusError as e:
            st.error(f"API error (status {e.status_code}). Please try again later.")
        except Exception as e:
            st.error(f"Something went wrong: {e}")

for task, question, answer in reversed(st.session_state.chat):
    st.subheader(task)
    st.markdown("**Input:** " + question)
    st.markdown(answer)
    st.divider()

if st.button("Clear Chat"):
    st.session_state.chat = []
    st.rerun()
