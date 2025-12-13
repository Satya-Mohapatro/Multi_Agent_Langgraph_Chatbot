from src.backend.state_graph import app
from src.backend.threads import get_thread_messages
from src.backend.rag import ingest_pdf_for_thread
from langchain_core.messages import HumanMessage
import os

def safe_invoke(state, config):
    """Wrapper to prevent crashes if LLM hits quota/errors."""
    try:
        return app.invoke(state, config=config)
    except Exception as e:
        print("\n[LLM ERROR] →", str(e))
        return {"messages": []}


print("\n=== 1. TEST: Basic chat ===")
thread_id = "test-thread-1"

config = {"configurable": {"thread_id": thread_id}}
state = {"messages": [HumanMessage(content="Hello, who are you?")]}

result = safe_invoke(state, config=config)
if result["messages"]:
    print("Assistant:", result["messages"][-1].content)


print("\n=== 2. TEST: Check thread existence (MemorySaver) ===")
print("Threads: MemorySaver does NOT support listing threads (expected).")


print("\n=== 3. TEST: Continue chat in same thread ===")
state2 = {"messages": [HumanMessage(content="Tell me a joke.")]}

result2 = safe_invoke(state2, config=config)
if result2["messages"]:
    print("Assistant:", result2["messages"][-1].content)


print("\n=== 4. TEST: Retrieve stored messages from MemorySaver ===")
msgs = get_thread_messages(thread_id)

if not msgs:
    print("No stored messages found for thread:", thread_id)
else:
    for m in msgs:
        preview = m.content[:80] if isinstance(m.content, str) else str(m.content)
        print(f"{m.type}: {preview}...")


print("\n=== 5. TEST: RAG PDF ingestion ===")
PDF_PATH = "sample.pdf"

if os.path.exists(PDF_PATH):
    with open(PDF_PATH, "rb") as f:
        pdf_bytes = f.read()

    meta = ingest_pdf_for_thread(pdf_bytes, thread_id, "sample.pdf")
    print("PDF metadata:", meta)
else:
    print("PDF not found → skipping ingestion test.")


print("\n=== 6. TEST: Ask a question about the PDF document ===")
if os.path.exists(PDF_PATH):
    state3 = {"messages": [HumanMessage(content="Give summary of this document.")]}

    result3 = safe_invoke(state3, config=config)
    if result3["messages"]:
        print("Assistant:", result3["messages"][-1].content)
else:
    print("PDF not found → skipping question test.")
