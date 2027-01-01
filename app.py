import json
import os

import streamlit as st
from openai import OpenAI, OpenAIError

st.set_page_config(
    page_title="AI Chat Assistant",
    page_icon="🤖"
)

st.title("🤖 AI Chat Assistant")
st.write("Chat with an AI assistant powered by OpenAI.")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if not api_key:
    st.info("Please configure the API key in app settings.")
    st.stop()

client = OpenAI(api_key=api_key, timeout=30, max_retries=1)

st.sidebar.header("Chat Settings")

instructions = st.sidebar.text_area(
    "Custom instructions",
    "You are a helpful assistant. Give clear, simple answers."
)

temperature = st.sidebar.slider(
    "Temperature", 0.0, 1.0, 0.7, 0.1
)

max_tokens = st.sidebar.slider(
    "Maximum output tokens", 100, 1000, 400, 100
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "input_tokens" not in st.session_state:
    st.session_state.input_tokens = 0
    st.session_state.output_tokens = 0

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.input_tokens = 0
    st.session_state.output_tokens = 0
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Type your message")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    user_message = {"role": "user", "content": prompt}

    # Limit the number of previous messages sent.
    history = st.session_state.messages[-12:]

    messages = [
        {
            "role": "system",
            "content": instructions +
            '\nReturn JSON with a single key "answer".'
        },
        *history,
        user_message
    ]

    try:
        with st.spinner("Generating response..."):
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                response_format={"type": "json_object"}
            )

        if response.usage:
            st.session_state.input_tokens += response.usage.prompt_tokens
            st.session_state.output_tokens += response.usage.completion_tokens

        choice = response.choices[0]
        if choice.finish_reason == "length":
            st.warning("Response limit reached. Increase output tokens.")
        else:
            data = json.loads(choice.message.content or "{}")
            answer = data.get("answer")

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Invalid response format")

            st.session_state.messages.extend([
                user_message,
                {"role": "assistant", "content": answer}
            ])

            with st.chat_message("assistant"):
                st.markdown(answer)

    except OpenAIError:
        st.error("API request failed. Check API access, billing or try later.")
    except (ValueError, TypeError, AttributeError):
        st.error("The response format was unexpected. Please try again.")

st.sidebar.subheader("Token Usage")
st.sidebar.write("Input:", st.session_state.input_tokens)
st.sidebar.write("Output:", st.session_state.output_tokens)

with st.sidebar.expander("Estimated cost"):
    input_rate = st.number_input(
        "Input USD per 1M tokens", min_value=0.0,
        value=0.0, format="%.4f"
    )
    output_rate = st.number_input(
        "Output USD per 1M tokens", min_value=0.0,
        value=0.0, format="%.4f"
    )

    if input_rate > 0 and output_rate > 0:
        cost = (
            st.session_state.input_tokens * input_rate
            + st.session_state.output_tokens * output_rate
        ) / 1_000_000
        st.write(f"Estimated cost: ${cost:.6f}")
    else:
        st.caption("Enter current model rates from API pricing.")
