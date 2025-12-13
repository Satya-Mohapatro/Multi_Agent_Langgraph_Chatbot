import os
from dotenv import load_dotenv
load_dotenv()
print("LOADED KEY:", os.environ.get("GEMINI_API_KEY"))
if not os.environ.get("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY NOT FOUND!")

from sentence_transformers import SentenceTransformer
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

LLM_MODEL = "models/gemini-2.5-flash"

llm = ChatGoogleGenerativeAI(
    model=LLM_MODEL,
    temperature=0.2,
    api_key=os.environ.get("GEMINI_API_KEY")
)

EMBED_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

checkpointer = MemorySaver()

THREAD_RETRIEVERS = {}
THREAD_METADATA = {}
