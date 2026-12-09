import json

import httpx

from olist_agent.client import AgentClient

REPLY = {
    "thread_id": "t1",
    "status": "answered",
    "clarifying_question": None,
    "answer": "42",
    "sql": "SELECT 42",
    "columns": ["x"],
    "rows": [[42]],
    "error": None,
}


def make_client(seen: list[tuple[str, dict[str, str]]]) -> AgentClient:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=REPLY)

    http = httpx.Client(base_url="http://api", transport=httpx.MockTransport(handler))
    return AgentClient("http://api", http=http)


def test_ask_and_resume_post_to_the_right_endpoints() -> None:
    seen: list[tuple[str, dict[str, str]]] = []
    client = make_client(seen)

    assert client.ask("q?")["answer"] == "42"
    client.resume("t1", "all orders")

    assert seen == [
        ("/ask", {"question": "q?"}),
        ("/resume", {"thread_id": "t1", "reply": "all orders"}),
    ]
