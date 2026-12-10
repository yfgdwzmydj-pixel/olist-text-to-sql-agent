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


def test_local_client_runs_the_graph_in_process() -> None:
    import duckdb

    from olist_agent.agent.graph import build_graph
    from olist_agent.agent.llm import LLMResponse
    from olist_agent.agent.nodes.schema import make_full_schema
    from olist_agent.agent.schema import Column, Table
    from olist_agent.client import LocalAgentClient

    class FakeLLM:
        replies = [
            '{"ambiguous": true, "clarifying_question": "Which orders?"}',
            "SELECT 2.5::DECIMAL(3,1) AS revenue",
            "Revenue is 2.5.",
        ]

        def complete(self, system: str, user: str) -> LLMResponse:
            return LLMResponse(self.replies.pop(0), 1, 1)

    table = Table("orders", "Orders.", (Column("total", "DECIMAL", "Total."),))
    graph = build_graph(FakeLLM(), duckdb.connect(), make_full_schema([table]), clarify=True)
    client = LocalAgentClient(graph)

    first = client.ask("Revenue?")
    assert first["status"] == "needs_clarification"
    second = client.resume(first["thread_id"], "All orders")
    assert second["status"] == "answered"
    assert second["rows"] == [[2.5]]  # Decimal serialized like the HTTP API does
