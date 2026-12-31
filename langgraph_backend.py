from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
# InMemorySaver (MemorySaver alias) RAM mein conversation state save karta hai
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# .env se GOOGLE_API_KEY load kar raha hoon
load_dotenv(override=True)

# gemini-3.1-flash-lite chat UI ke liye kaafi fast hai (~0.6-1s); timeout lagaya hai taaki silent hang na ho
llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", timeout=25, max_retries=1)


# add_messages reducer: naye messages append hote hain, purani chat history overwrite nahi hoti
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    # list mein return kar raha hoon taaki add_messages reducer append kar sake
    return {"messages": [response]}


# Checkpointer ke bina har invoke() fresh state se start hota hai; thread_id se chats alag rehti hain
# (Note: production mein RAM-based InMemorySaver ki jagah Postgres/SQLite checkpointer use hota hai)
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)
