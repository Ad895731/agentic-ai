import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph_backend import chatbot

# thread_id ek chat session ki identity hai — LangGraph checkpointer isi key ke under memory rakhta hai
CONFIG = {"configurable": {"thread_id": "thread-1"}}

# st.session_state -> dict: Streamlit har user input pe script top-to-bottom re-run karta hai,
# isliye UI pe dikhne wali chat history ko st.session_state mein rakhna zaroori hai
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

st.title("LangGraph + Gemini Chatbot")

# loading the conversation history on every rerun
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.text(message["content"])

# message format: {'role': 'user', 'content': 'Hi'} / {'role': 'assistant', 'content': 'Hello'}
user_input = st.chat_input("Type here")

if user_input:
    # first add user message to message_history & render it
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # backend LangGraph invoke: CONFIG['thread_id'] ki wajah se pichhli conversation LLM ko yaad rehti hai
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = chatbot.invoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=CONFIG,
                )
                # .text se clean string mil jati hai (Gemini list content blocks ke case mein bhi)
                ai_message = response["messages"][-1].text
                st.text(ai_message)
                # add assistant reply to message_history
                st.session_state["message_history"].append(
                    {"role": "assistant", "content": ai_message}
                )
            except Exception as exc:
                st.error(f"Error calling Gemini: {exc}")
