# Multi-Agent LangGraph Chatbot

A production-style conversational AI system built using **LangGraph**, **LangChain**, and **Google Gemini**, featuring tool-augmented reasoning, Retrieval-Augmented Generation (RAG), persistent memory, and full observability with **LangSmith**.

---

## Overview

This project demonstrates how modern LLM-powered applications are built using a **stateful, agent-based architecture**.  
The chatbot supports multi-turn conversations, dynamic tool usage, document-based question answering, and traceable execution for debugging and evaluation.

It is designed to be **modular**, **extensible**, and **portfolio-ready**, following best practices used in real-world GenAI systems.

---

## Key Features

### Multi-Agent Reasoning (LangGraph)
- Agent execution orchestrated using LangGraph
- ReAct-style reasoning loop
- State-based execution with checkpointed memory

### Tool-Augmented Intelligence
The agent dynamically decides when to use tools:
- Calculator (basic arithmetic)
- DuckDuckGo search
- Stock price retrieval (AlphaVantage)
- RAG tool for document-based queries

### Retrieval-Augmented Generation (RAG)
- Upload PDF documents via UI
- Documents are chunked and embedded locally
- FAISS used for similarity search
- Each chat thread maintains its own document context

### Persistent Memory
- Uses LangGraph `MemorySaver`
- Each conversation thread has isolated memory
- Enables coherent multi-turn conversations

### LangSmith Observability
- Full tracing of:
  - Agent reasoning steps
  - Tool calls
  - RAG retrieval
  - Errors and latency
- Useful for debugging, evaluation, and demos

### Streamlit Interface
- Chat-style UI
- Multiple chat threads
- PDF upload for RAG
- Debug visibility for agent behavior

---

## Tech Stack

- **LLM**: Google Gemini (via LangChain)
- **Agent Framework**: LangGraph
- **RAG**: FAISS + SentenceTransformers
- **Backend**: Python
- **Frontend**: Streamlit
- **Memory**: LangGraph MemorySaver
- **Observability**: LangSmith
- **APIs**: DuckDuckGo, AlphaVantage

---

## Use Cases

- AI assistants with tool usage
- Document-based Q&A systems
- Enterprise chatbots with memory
- RAG-powered knowledge assistants
- Interview-ready GenAI portfolio projects

---
## Author

**Satyanarayan Mohapatro**  
Data Science | Machine Learning | Generative AI

