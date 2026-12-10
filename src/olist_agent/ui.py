"""Streamlit chat UI for the agent.

Run with: ``streamlit run src/olist_agent/ui.py``.
With ``OLIST_API_URL`` set, the UI calls the FastAPI service; otherwise it builds the warehouse
if needed and runs the agent in-process (used on Streamlit Community Cloud).
Set ``APP_PASSWORD`` to require a password, e.g. on a public deployment.
"""

import hmac
import os

import httpx
import pandas as pd
import streamlit as st

from olist_agent.charts import choose_chart
from olist_agent.client import AgentClient, AgentReply, Client, LocalAgentClient

API_URL = os.environ.get("OLIST_API_URL")
EXAMPLES = (
    "What are the top 5 product categories by item revenue?",
    "How many orders were placed in each month of 2017?",
    "Which customer states have the slowest average delivery?",
    "Who are our best customers?",
)


@st.cache_resource(show_spinner="Preparing the data warehouse (first start takes about a minute)…")
def get_client() -> Client:
    if API_URL:
        return AgentClient(API_URL)
    import duckdb

    from olist_agent.agent.factory import build_clarifying_agent
    from olist_agent.config import WAREHOUSE_PATH
    from olist_agent.warehouse import ensure_warehouse

    ensure_warehouse()
    connection = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    return LocalAgentClient(build_clarifying_agent(connection))


def render_reply(reply: AgentReply) -> None:
    if reply["status"] == "needs_clarification":
        st.markdown(f"🤔 {_escape(reply['clarifying_question'] or '')}")
        return

    st.markdown(_escape(reply["answer"] or ""))
    if reply["error"]:
        st.warning("The agent could not run a valid query for this question.")
    if reply["rows"]:
        frame = pd.DataFrame(reply["rows"], columns=reply["columns"])
        chart = choose_chart(reply["columns"], reply["rows"])
        if chart and chart.kind == "line":
            st.line_chart(frame, x=chart.x, y=chart.y)
        elif chart:
            st.bar_chart(frame, x=chart.x, y=chart.y, sort=False)
        st.dataframe(frame, hide_index=True)
    if reply["sql"]:
        with st.expander("SQL"):
            st.code(reply["sql"], language="sql")


def handle(prompt: str) -> None:
    pending = st.session_state.pending_thread_id
    st.session_state.messages.append({"role": "user", "text": prompt})
    try:
        client = get_client()
        reply = client.resume(pending, prompt) if pending else client.ask(prompt)
    except httpx.HTTPError as error:
        st.session_state.messages.append({"role": "error", "text": str(error)})
        return
    st.session_state.pending_thread_id = (
        reply["thread_id"] if reply["status"] == "needs_clarification" else None
    )
    st.session_state.messages.append({"role": "assistant", "reply": reply})


def is_unlocked() -> bool:
    """Show a password screen when APP_PASSWORD is set; True once the right one is entered."""
    expected = os.environ.get("APP_PASSWORD")
    if not expected or st.session_state.get("unlocked"):
        return True
    st.title("🔒 Olist Text-to-SQL Agent")
    entered = st.text_input("Password", type="password")
    if entered and hmac.compare_digest(entered.encode(), expected.encode()):
        st.session_state.unlocked = True
        st.rerun()
    elif entered:
        st.error("Wrong password.")
    return False


def _escape(text: str) -> str:
    # Streamlit renders $...$ as LaTeX, which garbles amounts like "R$ 120".
    return text.replace("$", "\\$")


def main() -> None:
    st.set_page_config(page_title="Olist Text-to-SQL Agent", page_icon="🛒", layout="wide")
    if not is_unlocked():
        return
    st.title("🛒 Ask the Olist marketplace data")
    st.caption(
        "Plain-English questions about ~100k Brazilian e-commerce orders (2016–2018). "
        "The agent writes SQL, checks it, runs it, and explains the result."
    )
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_thread_id", None)

    with st.sidebar:
        st.subheader("Try an example")
        for example in EXAMPLES:
            if st.button(example, use_container_width=True):
                handle(example)
        if st.button("New conversation", type="secondary"):
            st.session_state.messages = []
            st.session_state.pending_thread_id = None

    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(_escape(message["text"]))
        elif message["role"] == "error":
            st.error(f"Could not reach the agent: {message['text']}")
        else:
            with st.chat_message("assistant"):
                render_reply(message["reply"])

    placeholder = (
        "Answer the question above…"
        if st.session_state.pending_thread_id
        else "Ask a question about orders, products, sellers, payments or reviews"
    )
    if prompt := st.chat_input(placeholder):
        handle(prompt)
        st.rerun()


main()
