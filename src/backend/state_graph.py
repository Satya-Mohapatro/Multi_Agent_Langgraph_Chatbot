from typing import TypedDict, List
from langchain_core.messages import BaseMessage

from langgraph.prebuilt import create_react_agent
from src.backend.config import llm, checkpointer
from src.backend.tools import ALL_TOOLS


class MessagesState(TypedDict):
    messages: List[BaseMessage]
    remaining_steps: int


app = create_react_agent(
    model=llm,
    tools=ALL_TOOLS,
    state_schema=MessagesState,
    checkpointer=checkpointer,
    name="multi_agent_bot",
)
