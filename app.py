import os
import uuid
from pathlib import Path
import json
import streamlit as st
from dotenv import load_dotenv
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_KEY = os.getenv("TAVILY_API_KEY")  

if not OPENAI_KEY:
    st.error("Missing OPENAI_API_KEY in .env")
    st.stop()

if not TAVILY_KEY:
    st.error("Missing TAVILY_API_KEY in .env (get one free at tavily.com)")
    st.stop()

MEMORY_DIR = Path(".memory")
MEMORY_DIR.mkdir(exist_ok=True)

# Track titles for sessions
TITLE_FILE = MEMORY_DIR / "session_titles.json"
if not TITLE_FILE.exists():
    TITLE_FILE.write_text("{}", encoding="utf-8")

def load_titles():
    if TITLE_FILE.exists():
        return json.loads(TITLE_FILE.read_text(encoding="utf-8"))
    return {}

def save_titles(titles: dict):
    TITLE_FILE.write_text(json.dumps(titles, indent=2), encoding="utf-8")

def delete_conversation_file(session_id: str):
    """Delete a conversation file and return whether it was successful"""
    file_path = MEMORY_DIR / f"{session_id}.json"
    if file_path.exists():
        file_path.unlink()
        return True
    return False

llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.3)

SYSTEM_PROMPT = (
    f"You are a helpful, concise assistant. "
    f"Today's date is {datetime.now().strftime('%B %d, %Y')}. "
    f"Always try to use the search tool for current events or time-sensitive queries. "
    f"Leverage full conversation context. If unsure, say so honestly."
)

# General web search tool
search_tool = TavilySearchResults(max_results=5)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("user", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ]
)

tools = [search_tool]

agent = create_openai_tools_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

# Memory Handling
def get_session_history(session_id: str) -> FileChatMessageHistory:
    return FileChatMessageHistory(str(MEMORY_DIR / f"{session_id}.json"))

chatbot = RunnableWithMessageHistory(
    agent_executor,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="output",
)

# Streamlit UI Config
st.set_page_config(page_title="LangChain Chatbot", page_icon="💬", layout="centered")
st.title("💬 AI Assistant")
titles = load_titles()

# --- Session state init ---
if "active_session" not in st.session_state:
    st.session_state.active_session = str(uuid.uuid4())

# --- Sidebar with all sessions ---
st.sidebar.header("💬 Conversations")

def delete_conversation(sid):
    # Remove from titles
    if sid in titles:
        del titles[sid]
        save_titles(titles)
    delete_conversation_file(sid)

    # Reset session state if deleting active session
    if sid == st.session_state.active_session:
        st.session_state.active_session = str(uuid.uuid4())
        if "current_session_id" in st.session_state:
            st.session_state.current_session_id = None

    st.rerun()

# New chat button
if st.sidebar.button("➕ New Chat", use_container_width=True):
    st.session_state.active_session = str(uuid.uuid4())
    if "current_session_id" in st.session_state:
        st.session_state.current_session_id = None
    st.rerun()
for sid, title in sorted(titles.items(), key=lambda x: x[1] if x[1] else x[0]):
    col1, col2 = st.sidebar.columns([0.85, 0.15])

    # Highlight the active session
    is_active = sid == st.session_state.active_session
    button_style = "primary" if is_active else "secondary"

    if col1.button(title or sid, key=sid, type=button_style):
        if not is_active:
            st.session_state.active_session = sid
            st.session_state.current_session_id = None
            st.rerun()

    if col2.button(
        "🗑️", key=f"delete_{sid}", help="Delete this conversation", use_container_width=True
    ):
        delete_conversation(sid)

# --- Main Chat Display ---
history = get_session_history(st.session_state.active_session)

# Render messages from file
for message in history.messages:
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

# --- Chat Input ---
if user_input := st.chat_input("Type your message"):
    with st.chat_message("user"):
        st.markdown(user_input) 

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = chatbot.invoke(
                    {"input": user_input},
                    config={"configurable": {"session_id": st.session_state.active_session}},
                )
                answer = result.get("output", "").strip()
            except Exception as e:
                answer = f"⚠️ Error: {e}"
        st.markdown(answer)
    history = get_session_history(st.session_state.active_session)

    # Save conversation title if it's new
    if st.session_state.active_session not in titles:
        short_title = (user_input[:30] + "...") if len(user_input) > 30 else user_input
        titles[st.session_state.active_session] = short_title
        save_titles(titles)
    st.rerun()

