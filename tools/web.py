from langchain_community.retrievers import WikipediaRetriever , ArxivRetriever
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults

wiki_retriever = WikipediaRetriever(
    top_k_results=2,
    doc_content_chars_max=2000
)

@tool
def wiki_search(query: str) -> str:
    """
    Perform a wikipedia search using WikipediaRetriever and return the summary of the top result.

    Args:
        query (str): The search query.
    Returns:
        str: The summary of the top search result from Wikipedia.
    """
    docs = wiki_retriever.invoke(query)
    formatted_docs = "\n\n".join(
    f"SOURCE: {doc.metadata['source']}\nCONTENT:\n{doc.page_content}"
    for doc in docs
    )
    return formatted_docs


from langchain_community.retrievers import ArxivRetriever
from langchain_core.tools import tool

arxiv_retriever = ArxivRetriever(
    load_max_docs=2
)

@tool
def arxiv_search(query: str) -> str:
    """Search arXiv papers relevant to a query."""
    
    docs = arxiv_retriever.invoke(query)

    formatted = "\n\n".join(
        f"Title: {doc.metadata.get('Title')}\n"
        f"Summary: {doc.page_content}"
        for doc in docs
    )

    return formatted


search = DuckDuckGoSearchResults()

@tool
def web_search(query: str) -> str:
    """Perform a web search using DuckDuckGoSearchResults and return the top results."""
    results = search.run(query)
    return results 