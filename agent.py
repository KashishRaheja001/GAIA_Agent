import os

import torch
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_google_genai import ChatGoogleGenerativeAI

from tools.math import add_numbers, subtract_numbers, multiply_numbers, divide_numbers, power_numbers, sqrt_number, log_number, factorial_number, gcd_numbers
from tools.web import wiki_search, arxiv_search, web_search

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFaceEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.tools import tool

from supabase import create_client


load_dotenv()

with open("sys_prompt.txt", "r" , encoding="utf-8") as f:
    system_prompt = f.read()
print(system_prompt)

sys_msg = SystemMessage(content=system_prompt)

device = "cuda" if torch.cuda.is_available() else "cpu"

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": device}
)

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

vector_store = SupabaseVectorStore(
    client=supabase,
    table_name="documents",
    query_name="match_documents",
    embedding=embeddings
)

retriever = vector_store.as_retriever()

@tool
def search_supabase(query: str) -> str:
    """Searches your Supabase knowledge base."""
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)

tools = [ 
    add_numbers, 
    subtract_numbers,
    multiply_numbers,
    divide_numbers, 
    power_numbers, 
    sqrt_number, 
    log_number,
    factorial_number,
    gcd_numbers,
    wiki_search,
    arxiv_search,
    web_search,
    search_supabase
]

def build_graph(provider: str = "google"):
    """Build the graph"""
    # Load environment variables from .env file
    if provider == "google":
        # Google Gemini
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
    elif provider == "huggingface":
        # TODO: Add huggingface endpoint
        llm = ChatHuggingFace(
            llm=HuggingFaceEndpoint(
                repo_id="meta-llama/Llama-2-7b-chat-hf",
                temperature=0,
                huggingfacehub_api_token=os.getenv("HF_TOKEN")
            ),
            verbose=True
        )
    else:
        raise ValueError("Invalid provider. Choose 'google', 'groq' or 'huggingface'.")
    
    llm_with_tools = llm.bind_tools(tools)

#  nodes 

    def assistant(state: MessagesState):
        """ The assistant node that generates a response based on the conversation history and tools available. 
        It uses the llm to generate a response and can call tools as needed.
        """
        return{"messages" : [llm_with_tools.invoke(state.messages)]}

    # def retriever(state: MessagesState): 
    #     """ The retriever node that retrieves relevant information from the vector store based on the conversation history. 
    #     It uses the create_retriever_tool to retrieve relevant information and adds it to the conversation history.
    #     """
    #     similar_questions = vector_store.similarity_search(
    #         state["messages"][0].content,
    #         k=3
    #     )

    #     if similar_questions:
    #         example_msg = HumanMessage(
    #             content=f"Here I provide a similar question and answer for reference: \n\n{similar_questions[0].page_content}",
    #         )
    #         return {"messages" : [ sys_msg]  + state["messages"] + example_msg}
        
    #     else: 
    #         return{ "messages" : [sys_msg] + state["messages"]}

    def retriever_node(state: MessagesState):

        docs = retriever.invoke(state["messages"][0].content)

        if docs:
            example_msg = HumanMessage(
                content=f"Here I provide a similar question and answer for reference:\n\n{docs[0].page_content}"
            )

            return {"messages": [sys_msg] + state["messages"] + [example_msg]}

        else:
            return {"messages": [sys_msg] + state["messages"]}

    builder = StateGraph(MessagesState) 
    builder.add_node("assistant" , assistant)
    builder.add_node("retriever" , retriever_node)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START , "retriever")
    builder.add_edge("retriever" , "assistant")
    builder.add_conditional_edges("assistant" , tools_condition)
    builder.add_edge("tools" , "assistant")

    return builder.compile()

if __name__ == "__main__":
    question = "When was a picture of St. Thomas Aquinas first added to the Wikipedia page on the Principle of double effect?"
    graph = build_graph(provider="huggingface")
    messages = [HumanMessage(content=question)]
    messages = graph.invoke({"messages": messages})
    for m in messages["messages"]:
        m.pretty_print()
