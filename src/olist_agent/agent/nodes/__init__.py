"""Graph nodes. Each ``make_*`` factory returns a :class:`Node`."""

from typing import Any, Protocol

from olist_agent.agent.state import AgentState


class Node(Protocol):
    """A graph step: takes the current state, returns the keys it updates."""

    def __call__(self, state: AgentState) -> dict[str, Any]: ...
