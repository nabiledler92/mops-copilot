from __future__ import annotations

from mops_copilot.rag.graph import IDK, build_prompt, build_rag_graph, extract_citations
from mops_copilot.rag.models import Chunk, Hit


def _hit(doc_id: str, score: float, text: str = "text") -> Hit:
    return Hit(Chunk(f"{doc_id}#000", doc_id, 0, text, title=doc_id.upper()), score)


HITS = [
    _hit("pb_webinar", 0.82, "Send three reminder emails."),
    _hit("pm_webinar_jun", 0.61),
    _hit("brief_c03", 0.12),
]


def test_retrieve_then_generate_with_citations() -> None:
    asked: list[tuple[str, int]] = []
    prompts: list[str] = []

    def retrieve(q: str, k: int) -> list[Hit]:
        asked.append((q, k))
        return HITS

    def model(prompt: str) -> str:
        prompts.append(prompt)
        return "Three reminders are sent [pb_webinar]. Speakers matter [made_up][pm_webinar_jun]."

    graph = build_rag_graph(retrieve, model, top_k=4, min_score=0.3)
    out = graph.invoke({"question": "How many reminder emails?"})

    assert asked == [("How many reminder emails?", 4)]
    assert [h["doc_id"] for h in out["hits"]] == ["pb_webinar", "pm_webinar_jun"]
    assert out["citations"] == ["pb_webinar", "pm_webinar_jun"]  # made_up is dropped
    assert out["abstained"] is False
    assert 'doc_id="pb_webinar"' in prompts[0]
    assert "brief_c03" not in prompts[0]  # below min_score
    assert prompts[0].endswith("Question: How many reminder emails?")


def test_k_in_the_input_overrides_the_default() -> None:
    seen: list[int] = []

    def retrieve(q: str, k: int) -> list[Hit]:
        seen.append(k)
        return []

    build_rag_graph(retrieve, lambda p: "", top_k=5).invoke({"question": "q", "k": 2})
    assert seen == [2]


def test_nothing_relevant_means_i_dont_know_without_a_model_call() -> None:
    def model(prompt: str) -> str:
        raise AssertionError("the model should not be called")

    graph = build_rag_graph(lambda q, k: [_hit("brief_c03", 0.1)], model, min_score=0.3)
    out = graph.invoke({"question": "What is the capital of France?"})
    assert out == {
        "question": "What is the capital of France?",
        "hits": [],
        "answer": IDK,
        "citations": [],
        "abstained": True,
    }


def test_model_saying_it_doesnt_know_is_recorded() -> None:
    out = build_rag_graph(lambda q, k: HITS, lambda p: IDK).invoke({"question": "q"})
    assert out["abstained"] is True
    assert out["citations"] == []


def test_extract_citations_keeps_order_and_drops_unknown_ids() -> None:
    answer = "A [b]. B [a][b]. C [zz]. D [ a ]."
    assert extract_citations(answer, {"a", "b"}) == ["b", "a"]


def test_prompt_escapes_titles() -> None:
    prompt = build_prompt("q", [_hit('x"y', 0.9).as_dict()])
    assert 'doc_id="x&quot;y"' in prompt
