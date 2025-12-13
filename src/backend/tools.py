import requests
from langchain_core.tools import tool
from typing import Optional

from src.backend.config import THREAD_RETRIEVERS, THREAD_METADATA


@tool
def calculator(a: float, b: float, operation: str):
    """
    Perform arithmetic: add, sub, mul, div
    """
    try:
        if operation == "add":
            return {"result": a + b}
        if operation == "sub":
            return {"result": a - b}
        if operation == "mul":
            return {"result": a * b}
        if operation == "div":
            if b == 0:
                return {"error": "Division by zero"}
            return {"result": a / b}
        return {"error": f"Unknown operation '{operation}'"}
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str):
    """
    Fetch current stock price using AlphaVantage (demo key)
    """
    url = (
        "https://www.alphavantage.co/query"
        "?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        "&apikey=demo"
    )
    try:
        data = requests.get(url).json()
        return {"symbol": symbol, "data": data}
    except Exception as e:
        return {"error": f"Failed to fetch stock price: {str(e)}"}

@tool
def simple_ddg_search(query: str):
    """
    Perform a simple DuckDuckGo search using the HTML endpoint.
    """
    import requests
    import re

    url = "https://duckduckgo.com/html/"
    params = {"q": query}

    try:
        response = requests.get(url, params=params, timeout=10)
        html = response.text

        # Extract plain text results
        results = re.findall(r'nofollow">(.+?)</a>', html)
        return {"query": query, "results": results[:5]}

    except Exception as e:
        return {"error": str(e)}


@tool
def rag_tool(query: str, thread_id: Optional[str] = None):
    """
    Retrieve document chunks for the given thread_id.
    """
    if thread_id is None:
        return {"error": "thread_id missing"}

    retriever = THREAD_RETRIEVERS.get(thread_id)
    if retriever is None:
        return {"error": f"No document indexed for thread_id={thread_id}"}

    results = retriever.invoke(query)
    context = [doc.page_content for doc in results]
    meta = [doc.metadata for doc in results]

    return {
        "query": query,
        "context": context,
        "metadata": meta,
        "source_file": THREAD_METADATA.get(thread_id, {}).get("filename")
    }


# export list of tools
ALL_TOOLS = [calculator, get_stock_price, simple_ddg_search, rag_tool]
