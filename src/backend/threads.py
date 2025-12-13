from src.backend.config import checkpointer
from langchain_core.messages import BaseMessage
from typing import List


def list_threads():
    """
    MemorySaver cannot list threads.
    We simulate it by returning a static note.
    """
    return ["MemorySaver does not support listing threads."]


def get_thread_messages(thread_id: str) -> List[BaseMessage]:
    """
    Retrieve messages from a thread using app.get_state(),
    because MemorySaver does NOT support direct access.
    """
    from src.backend.state_graph import app  # imported here to avoid circular import

    config = {"configurable": {"thread_id": thread_id}}

    # Get stored state
    state = app.get_state(config)

    # LangGraph stores messages in state["messages"]
    msgs = state.values.get("messages", [])

    return msgs
