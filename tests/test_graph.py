from mops_copilot.graph import build_graph


def test_graph_returns_model_answer() -> None:
    seen: list[str] = []

    def fake_model(question: str) -> str:
        seen.append(question)
        return "Cost per lead rose because campaign X paused."

    graph = build_graph(fake_model)
    result = graph.invoke({"question": "Why did CPL rise in October?"})

    assert seen == ["Why did CPL rise in October?"]
    assert result["answer"] == "Cost per lead rose because campaign X paused."
