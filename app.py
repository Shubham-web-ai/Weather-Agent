
import streamlit as st
from main import run_agent

st.set_page_config(
    page_title="Weather AI Agent",
    page_icon="🌦️",
    layout="centered"
)

st.title("🌦️ Weather AI Agent")
st.caption("Ask me about current weather anywhere in the world.")

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
prompt = st.chat_input("Ask about weather in any city...")

if prompt:
    # Display user message
    st.chat_message("user").markdown(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Checking weather..."):
            try:
                response = run_agent(prompt)
                st.markdown(response)

            except Exception as e:
                response = f"Error: {e}"
                st.error(response)

    # Save agent response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
