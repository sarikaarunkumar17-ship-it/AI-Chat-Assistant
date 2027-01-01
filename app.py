import streamlit as st
from google import genai
from google.genai import types
import json

st.set_page_config(
    page_title="AI Chat Assistant",
    page_icon="🤖"
)

st.title("🤖 AI Chat Assistant")
st.caption("Powered by Google Gemini")

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    st.info("Please configure GEMINI_API_KEY in app settings.")
    st.stop()

client = genai.Client(api_key=api_key)

st.sidebar.header("Chat Settings")

instructions = st.sidebar.text_area(
    "Custom Instructions",
    "You are a helpful beginner-friendly AI assistant."
)

temperature = st.sidebar.slider(
    "Temperature", 0.0, 1.0, 0.7, 0.1
)

max_tokens = st.sidebar.slider(
    "Maximum Output Tokens", 100, 2000, 500, 100
)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "tokens" not in st.session_state:
    st.session_state.tokens = 0

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.session_state.tokens = 0
    st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask your question")

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    contents = []

    for msg in st.session_state.messages[-12:]:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part(text=msg["content"])]
            )
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part(text=prompt)]
        )
    )

    try:
        with st.spinner("Generating response..."):
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=instructions,
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                    response_mime_type="application/json",
                    response_schema={
                        "type": "OBJECT",
                        "properties": {
                            "answer": {"type": "STRING"}
                        },
                        "required": ["answer"]
                    }
                )
            )

        if response.usage_metadata:
            st.session_state.tokens += (
                response.usage_metadata.total_token_count or 0
            )

        data = json.loads(response.text or "{}")
        answer = data.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Empty response")

        st.session_state.messages.extend([
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer}
        ])

        with st.chat_message("assistant"):
            st.markdown(answer)
            
    except Exception as e:
        st.error(f"Error type: {type(e).__name__}")
        code = getattr(e, "code", None)
        if isinstance(code, int):
            st.write(f"API status code: {code}")

st.sidebar.subheader("Token Usage")
st.sidebar.write(st.session_state.tokens)
st.sidebar.caption("Total tokens used in this chat session.")
