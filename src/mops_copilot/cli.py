"""Ask one question from the command line: `uv run mops-ask "..."`."""

from __future__ import annotations

import sys

from mops_copilot.config import load_settings
from mops_copilot.graph import build_graph, make_claude_call


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('usage: mops-ask "your question"', file=sys.stderr)
        return 2
    settings = load_settings()
    graph = build_graph(make_claude_call(settings.anthropic_model, settings.max_tokens))
    result = graph.invoke({"question": " ".join(args)})
    print(result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
