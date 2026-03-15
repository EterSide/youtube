import os
import streamlit as st
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from rag import retrieve_relevant_chunks, process_and_store_transcript

API_KEY = "18267f4b45b64b8e8974c0fced00c7d3.AJfwrxGEHqnuqLJB"
MODEL_NAME = "glm-4.7"
BASE_URL = "https://api.z.ai/api/coding/paas/v4"

# Define the Agent State
class AgentState(TypedDict):
    video_id: str
    query: str
    chat_history: list[dict] # Previous Q&A
    retrieved_context: str
    messages: list[BaseMessage]
    final_answer: str

# Initialize the LLM via Langchain wrapper for compatibility
llm = ChatOpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    model=MODEL_NAME,
    streaming=True,
    temperature=0.7,
    max_tokens=2048
)

def retrieve_node(state: AgentState) -> AgentState:
    """
    Search ChromaDB for relevant chunks based on the query.
    """
    import time
    print(f"[{time.strftime('%H:%M:%S')}] 🔍 [Retriever Node] Searching for relevant context...")
    context = retrieve_relevant_chunks(state["video_id"], state["query"])
    
    if not context:
        context = "관련된 자막 내용을 찾을 수 없습니다."
        
    print(f"[{time.strftime('%H:%M:%S')}] 🔍 [Retriever Node] Context retrieved: {len(context)} chars")
    
    state["retrieved_context"] = context
    return state


def generate_node(state: AgentState) -> AgentState:
    """
    Generate an answer using the retrieved context and the query.
    """
    import time
    print(f"[{time.strftime('%H:%M:%S')}] ✍️ [Generator Node] Preparing messages for LLM...")
    
    context = state.get("retrieved_context", "")
    query = state.get("query", "")
    chat_history = state.get("chat_history", [])
    
    system_prompt = (
        "당신은 유튜브 강의 내용을 기반으로 질문에 답변하는 전문가 도우미입니다.\n"
        "아래 제공된 [검색된 자막 내용]을 바탕으로 사용자의 질문에 정확하고 친절하게 답변해주세요.\n"
        "검색된 자막 내용만으로 판단할 수 없는 질문이라면, 영상 내용에 해당 정보가 없다고 솔직하게 안내해주세요.\n\n"
        f"=== 검색된 자막 내용 ===\n{context}\n=== 자막 끝 ===\n"
    )
    
    # 构建 Langchain Messages 
    # (Note: We use normal dictionaries in chat_history, translate them here to Langchain message objects)
    messages = [SystemMessage(content=system_prompt)]
    
    # We add limited chat history to keep context windows small, e.g. last 4 messages
    for msg in chat_history[-4:]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            # Just add as string content for history context 
            # We use SystemMessage to inject assistant history or an AIMessage if available. Let's stick to simple strings
             messages.append(SystemMessage(content=f"이전 답변: {msg['content']}"))
             
    messages.append(HumanMessage(content=query))
    
    # Save prepared messages to state so Streamlit can stream them
    state["messages"] = messages
    
    return state

# Build the Graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("retriever", retrieve_node)
workflow.add_node("generator", generate_node)

# Set up edges
workflow.set_entry_point("retriever")
workflow.add_edge("retriever", "generator")
workflow.add_edge("generator", END)

# Compile graph
app_graph = workflow.compile()


def stream_graph_response(state: AgentState):
    """
    Executes the langgraph and streams the final generator's LLM response.
    """
    import time
    
    # 1. Run the graph up to the generator node
    # The compiled graph normally runs end-to-end. 
    # We can just run it to prepare the state, then stream the LLM directly here for Streamlit nicely.
    final_state = app_graph.invoke(state)
    
    messages = final_state["messages"]
    
    print(f"[{time.strftime('%H:%M:%S')}] 🚀 [Streamer] Sending request to {MODEL_NAME}...")
    start_time = time.time()
    
    try:
        # Enable Langchain streaming
        for chunk in llm.stream(messages):
             if chunk.content:
                 yield chunk.content
                 
        print(f"[{time.strftime('%H:%M:%S')}] 🎉 [Streamer] Answer completed! (Time: {time.time() - start_time:.2f}s)")
    except Exception as e:
         print(f"[{time.strftime('%H:%M:%S')}] ❌ API Error: {e}")
         yield f"\nAPI 오류가 발생했습니다: {e}"
