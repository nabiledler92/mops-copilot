"""Phase 0: a one-node LangGraph that makes a single model call.

When LANGSMITH_TRACING=true the graph run, the node and the Claude call all
appear as one trace in LangSmith, with inputs, outputs, tokens and latency.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

SYSTEM_PROMPT = (
    "You are a marketing operations copilot. Answer the question clearly and "
    "briefly. If you do not know, say so."
)

# Takes a question, returns the answer text.
ModelCall = Callable[[str], str]


class State(TypedDict, total=False):
    question: str
    answer: str


def make_claude_call(model: str, max_tokens: int, system: str = SYSTEM_PROMPT) -> ModelCall:
    """Build a model call backed by the Anthropic SDK, traced by LangSmith."""
    import anthropic
    from langsmith.wrappers import wrap_anthropic

    client = wrap_anthropic(anthropic.Anthropic())

    def call(question: str) -> str:
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            output_config={"effort": "low"},
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": question}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in response.content if b.type == "text")

    return call


def build_graph(call_model: ModelCall) -> Any:
    """Compile the graph. The model call is injected so tests need no network."""

    def answer(state: State) -> State:
        return {"answer": call_model(state["question"])}

    builder = StateGraph(State)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile()
