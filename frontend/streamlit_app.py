import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import uuid
import os
from typing import List

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from src.backend import (
    app,
    ingest_pdf_for_thread,
    get_thread_messages,
)

#  THREAD MANAGEMENT (MemorySaver-safe)

def get_or_create_thread_id() -> str:
    """Return existing thread_id or create a new one."""
    if "threads" not in st.session_state:
        st.session_state.threads = {}   # thread_id → display_name

    if "current_thread_id" not in st.session_state:
        tid = new_thread_id()
        st.session_state.current_thread_id = tid
        st.session_state.threads[tid] = "New Chat"

    return st.session_state.current_thread_id


def new_thread_id() -> str:
    """Create & register a local session-only thread."""
    tid = str(uuid.uuid4())[:8]
    if "threads" not in st.session_state:
        st.session_state.threads = {}

    st.session_state.threads[tid] = f"Chat {len(st.session_state.threads) + 1}"
    st.session_state.current_thread_id = tid
    return tid


def switch_thread(thread_id: str):
    st.session_state.current_thread_id = thread_id


#  MESSAGE RENDERER — Safe for Gemini outputs

def render_message(msg: BaseMessage):
    """Render Message object to Streamlit chat bubble."""
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)

    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            content = msg.content

            if isinstance(content, str):
                st.markdown(content)

            elif isinstance(content, list):
                # Gemini sometimes returns list[dict]
                for chunk in content:
                    if isinstance(chunk, dict) and "text" in chunk:
                        st.markdown(chunk["text"])
                    else:
                        st.write(chunk)
            else:
                st.write(content)

    else:
        # Tool, system messages — avoid clutter but show if needed
        with st.expander(f"({msg.type}) message"):
            st.write(msg.content)

#  CALL AGENT

def call_agent(thread_id: str, user_input: str) -> List[BaseMessage]:
    """Send message → return new messages."""
    state = {"messages": [HumanMessage(content=user_input)]}
    config = {"configurable": {"thread_id": thread_id}}

    try:
        result = app.invoke(state, config=config)
        return result.get("messages", [])
    except Exception as e:
        st.error(f"[LLM ERROR] → {e}")
        return []

#  STREAMLIT PAGE CONFIG

st.set_page_config(
    page_title="Multi-Agent LangGraph Chatbot",
    page_icon="🤖",
    layout="wide",
)

st.title("Multi-Agent LangGraph Chatbot")
st.caption("LangGraph 1.x • Gemini • RAG • Tools • Multi-thread chat UI")



#  SIDEBAR → Thread control + RAG Upload
with st.sidebar:
    st.subheader(" Conversations")

    current_thread_id = get_or_create_thread_id()
    threads = st.session_state.threads

    # Thread selector
    if threads:
        thread_ids = list(threads.keys())
        labels = [f"{threads[tid]} ({tid})" for tid in thread_ids]

        idx = thread_ids.index(current_thread_id)

        chosen = st.selectbox(
            "Select chat",
            options=list(range(len(thread_ids))),
            index=idx,
            format_func=lambda i: labels[i]
        )
        switch_thread(thread_ids[chosen])

    # Create new chat
    if st.button(" New Chat"):
        new_thread_id()
        st.rerun()

    st.markdown("---")
    st.subheader(" Add Document (RAG)")

    uploaded = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        key="pdf_upload",
    )

    if uploaded is not None:
        pdf_bytes = uploaded.read()
        with st.spinner("Indexing PDF for this thread..."):
            meta = ingest_pdf_for_thread(
                pdf_bytes,
                st.session_state.current_thread_id,
                uploaded.name,
            )
        st.success(f"PDF ingested  ({meta.get('num_chunks', 'N/A')} chunks)")
        st.json(meta)


    st.markdown("---")
    st.caption(f"Thread ID: `{current_thread_id}`")

#  MAIN CHAT WINDOW

current_thread_id = st.session_state.current_thread_id

# Load chat history from MemorySaver
history = get_thread_messages(current_thread_id)

# Show history
for m in history:
    if m.type in ("human", "ai"):
        render_message(m)

# Chat input
user_input = st.chat_input("Type your message...")

if user_input:
    # Render user's message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # Call agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            messages = call_agent(current_thread_id, user_input)

            # Find AI message
            ai_msgs = [m for m in messages if isinstance(m, AIMessage)]
            if ai_msgs:
                render_message(ai_msgs[-1])
            else:
                st.warning(" No AI response received.")

    st.rerun()
