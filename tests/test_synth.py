"""Tests for the synthetic world: determinism, the planted stories, and that docs,
eval set and schema all agree with the generated data."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from mops_copilot.synth import catalog as cat
from mops_copilot.synth import metrics as m
from mops_copilot.synth.docs import build_docs
from mops_copilot.synth.evalset import IDK, build_evalset
from mops_copilot.synth.output import write_world
from mops_copilot.synth.schema import TABLES, TRUTH_TABLES, render_sql
from mops_copilot.synth.world import World, generate

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world() -> World:
    return generate(42)


def _write(seed: int, out: Path) -> dict[str, str]:
    w = generate(seed)
    manifest = write_world(w, build_docs(w), build_evalset(w), out)
    return dict(manifest["sha256"])


# ---------- reproducibility ----------
def test_same_seed_gives_identical_files(tmp_path: Path) -> None:
    assert _write(42, tmp_path / "a") == _write(42, tmp_path / "b")


def test_different_seed_gives_different_data(tmp_path: Path) -> None:
    a, b = _write(42, tmp_path / "a"), _write(7, tmp_path / "b")
    assert a["tables/leads.csv"] != b["tables/leads.csv"]


def test_committed_eval_set_matches_generator(world: World) -> None:
    committed = (ROOT / "evals" / "eval_v0.jsonl").read_text(encoding="utf-8")
    regenerated = "".join(
        json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in build_evalset(world)
    )
    assert committed == regenerated, "Run `uv run mops-data generate` and commit the result."


def test_schema_sql_is_in_sync() -> None:
    assert (ROOT / "sql" / "schema.sql").read_text() == render_sql()


def test_csv_headers_match_schema(tmp_path: Path) -> None:
    _write(42, tmp_path)
    for folder, tables in (("tables", TABLES), ("truth", TRUTH_TABLES)):
        for name, cols in tables.items():
            with (tmp_path / folder / f"{name}.csv").open() as f:
                assert next(csv.reader(f)) == [c for c, _ in cols], name


# ---------- planted stories ----------
def test_story_october_cpl_rise(world: World) -> None:
    sep, octo = m.monthly_paid_cpl(world, 9), m.monthly_paid_cpl(world, 10)
    assert octo.cpl > sep.cpl * 1.2
    assert abs(octo.spend - sep.spend) / sep.spend < 0.1  # spend about flat
    c02_after = m.spend(world, cat.RETARGETING_PAUSE, cat.END, ["C02"])
    assert c02_after == 0
    c01_daily_sep = m.spend(world, date(2026, 9, 1), date(2026, 9, 30), ["C01"]) / 30
    c01_daily_oct = m.spend(world, date(2026, 10, 6), date(2026, 10, 31), ["C01"]) / 26
    assert c01_daily_oct > c01_daily_sep + 300


def test_story_utm_bug(world: World) -> None:
    window = m.leads(world, cat.UTM_BUG_START, cat.UTM_BUG_END, channel="google_search")
    assert window == []
    assert m.utm_bug_misattributed(world) > 30
    jun = m.paid_cpl(world, date(2026, 6, 1), date(2026, 6, 30), ["C03", "C04"])
    jul = m.paid_cpl(world, date(2026, 7, 1), date(2026, 7, 31), ["C03", "C04"])
    assert jul.cpl > jun.cpl * 1.5


def test_story_webinars(world: World) -> None:
    sep, jun = m.webinar_stats(world, "C06"), m.webinar_stats(world, "C07")
    assert sep.registrations > cat.WEBINARS["C06"].goal
    assert jun.registrations < cat.WEBINARS["C07"].goal
    assert sep.attendance_rate > jun.attendance_rate + 5
    assert next(iter(sep.by_source)) == "email"


def test_story_sequence_ab_test(world: World) -> None:
    s01 = m.sequence_stats(world, "S01", date(2026, 7, 1))
    s02 = m.sequence_stats(world, "S02", date(2026, 7, 1))
    assert s02.reply_rate > s01.reply_rate


def test_story_meta_test(world: World) -> None:
    meta = m.paid_cpl(world, date(2026, 5, 6), date(2026, 6, 16), ["C05"])
    assert meta.cpl > 225
    assert m.spend(world, date(2026, 6, 17), cat.END, ["C05"]) == 0


def test_golden_record_duplicates_exist(world: World) -> None:
    per_company: dict[str, set[str]] = {}
    for r in world.truth["entity_crosswalk"]:
        if r["entity_type"] == "account":
            per_company.setdefault(r["canonical_id"], set()).add(r["source_system"])
    both = [k for k, v in per_company.items() if v == {"apollo", "pipedrive"}]
    assert len(both) > 100
    canon = {a["canonical_account_id"]: a["canonical_name"] for a in world.truth["golden_accounts"]}
    orgs = {o["org_id"]: o["name"] for o in world.tables["pipedrive_organizations"]}
    renamed = [
        r
        for r in world.truth["entity_crosswalk"]
        if r["source_system"] == "pipedrive"
        and r["entity_type"] == "account"
        and orgs[r["source_id"]] != canon[r["canonical_id"]]
    ]
    assert len(renamed) > 50


def test_truth_is_not_in_public_tables(world: World) -> None:
    for name, cols in TABLES.items():
        assert not any("canonical" in c or "true_" in c for c, _ in cols), name
    for rows in world.tables.values():
        for r in rows[:1]:
            assert not any(k.startswith("_") for k in r)


def test_dates_stay_in_range(world: World) -> None:
    for r in world.tables["pipedrive_deals"]:
        assert cat.START <= r["created_date"] <= cat.END
        assert r["close_date"] is None or r["close_date"] <= cat.END


# ---------- docs and eval set ----------
def test_docs_reference_only_existing_docs(world: World) -> None:
    docs = build_docs(world)
    ids = {d.doc_id for d in docs}
    assert len(ids) == len(docs) == 25
    for d in docs:
        for ref in re.findall(r"\b(?:pm|pb|mtg|brief)_[a-z0-9_]+", d.body):
            assert ref in ids, f"{d.doc_id} mentions unknown doc {ref}"


def test_docs_quote_the_data(world: World) -> None:
    docs = {d.doc_id: d.body for d in build_docs(world)}
    sep = m.webinar_stats(world, "C06")
    assert f"Registrations: {sep.registrations} " in docs["pm_webinar_sep"]
    assert f"About {m.utm_bug_misattributed(world)} Google" in docs["pm_utm_incident"]
    oct_cpl = m.monthly_paid_cpl(world, 10, until=date(2026, 10, 26))
    assert m.money(oct_cpl.cpl) in docs["mtg_2026_10_27"]


def test_docs_facts_appear_in_their_source_docs(world: World) -> None:
    """Every fact in a docs question is stated in the docs it cites."""
    from mops_copilot.rag.evaluate import fact_found

    text = {d.doc_id: d.markdown() for d in build_docs(world)}
    for item in build_evalset(world):
        if item["slice"] != "docs":
            continue
        sources = " ".join(text[s] for s in item["source_ids"])
        for key, value in item["facts"].items():
            assert fact_found(sources, value), (item["id"], key, value)


def test_evalset_idk_matches_the_copilot() -> None:
    from mops_copilot.rag import graph
    from mops_copilot.synth import evalset

    assert evalset.IDK == graph.IDK


def test_eval_set_shape(world: World) -> None:
    items = build_evalset(world)
    doc_ids = {d.doc_id for d in build_docs(world)}
    assert 55 <= len(items) <= 65
    assert len({i["id"] for i in items}) == len(items)
    slices = {s: [i for i in items if i["slice"] == s] for s in ("docs", "data", "mixed")}
    assert all(len(v) >= 10 for v in slices.values())
    docs_kinds = Counter(i["kind"] for i in slices["docs"])
    assert docs_kinds["paraphrase"] >= 5 and docs_kinds["multi_doc"] >= 5
    assert docs_kinds["unanswerable"] >= 3
    for it in items:
        assert len(it["question"]) > 15
        assert it["reference_answer"]
        if it["kind"] == "unanswerable":
            assert it["slice"] == "docs" and not it["source_ids"] and not it["facts"], it["id"]
            assert it["reference_answer"] == IDK, it["id"]
            continue
        assert it["source_ids"], it["id"]
        if it["kind"] == "multi_doc":
            assert len(it["source_ids"]) >= 2, it["id"]
        for src in it["source_ids"]:
            if src.startswith("table:"):
                assert src.removeprefix("table:") in TABLES, src
            else:
                assert src in doc_ids, src
        kinds = {s.startswith("table:") for s in it["source_ids"]}
        expected = {"docs": {False}, "data": {True}, "mixed": {True, False}}[it["slice"]]
        assert kinds == expected, it["id"]


def test_load_db_needs_database_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from mops_copilot.synth.publish import load_db

    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(SystemExit, match="DATABASE_URL"):
        load_db(tmp_path)


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="needs TEST_DATABASE_URL")
def test_load_db_round_trip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import psycopg

    from mops_copilot.synth.publish import load_db

    url = os.environ["TEST_DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url)
    w = generate(42)
    write_world(w, build_docs(w), build_evalset(w), tmp_path)
    load_db(tmp_path)
    counts = load_db(tmp_path)  # loading twice must not duplicate rows
    assert counts["mops.leads"] == len(w.tables["leads"])
    sep = m.monthly_paid_cpl(w, 9)
    with psycopg.connect(url) as conn:
        row = conn.execute(
            "select sum(spend_usd) from mops.ad_spend_daily where date between "
            "'2026-09-01' and '2026-09-30' and campaign_id = any(%s)",
            (cat.PAID_MEDIA,),
        ).fetchone()
    assert row is not None and float(row[0]) == pytest.approx(sep.spend)


def test_cli_reads_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`mops-data` must pick up keys from .env, like `mops-ask` does."""
    from mops_copilot.synth import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    (tmp_path / ".env").write_text("DATABASE_URL=postgresql://from-dotenv.invalid/x\n")
    seen: dict[str, str | None] = {}

    def fake_load_db(data: Path, include_truth: bool = True) -> dict[str, int]:
        seen["url"] = os.environ.get("DATABASE_URL")
        return {}

    monkeypatch.setattr("mops_copilot.synth.publish.load_db", fake_load_db)
    assert cli.main(["load-db"]) == 0
    assert seen["url"] == "postgresql://from-dotenv.invalid/x"


def test_manifest_keys_use_forward_slashes_on_windows_too() -> None:
    from pathlib import PureWindowsPath

    from mops_copilot.synth.output import manifest_key

    root = PureWindowsPath(r"C:\data\generated")
    assert manifest_key(root / "tables" / "leads.csv", root) == "tables/leads.csv"


def test_every_reference_answer_states_its_facts() -> None:
    """The facts evaluator must give each reference answer full marks."""
    from mops_copilot.rag.evaluate import facts_recall

    for item in build_evalset(generate(42)):
        result = facts_recall({"answer": item["reference_answer"]}, {"facts": item["facts"]})
        assert result.get("score", 1.0) == 1.0, (item["id"], result)


def test_sync_evals_updates_changed_and_adds_new(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from mops_copilot.synth import publish

    items = [
        {
            "id": "d01",
            "slice": "docs",
            "question": "Q1?",
            "reference_answer": "A1",
            "source_ids": ["a"],
            "facts": {},
        },
        {
            "id": "d02",
            "slice": "docs",
            "question": "Q2?",
            "reference_answer": "A2 new",
            "source_ids": ["b"],
            "facts": {},
        },
        {
            "id": "d03",
            "slice": "docs",
            "question": "Q3?",
            "reference_answer": "A3",
            "source_ids": ["c"],
            "facts": {},
        },
    ]
    path = tmp_path / "evals.jsonl"
    path.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")

    def stored(item: dict[str, Any], uid: str) -> SimpleNamespace:
        ex = publish._example(item)
        return SimpleNamespace(
            id=uid, inputs=ex["inputs"], outputs=ex["outputs"], metadata=ex["metadata"]
        )

    old_d02 = {**items[1], "reference_answer": "A2 old"}
    old_x99 = {**items[0], "id": "x99"}
    calls: dict[str, list[Any]] = {"update": [], "create": []}

    class FakeClient:
        def has_dataset(self, **_: Any) -> bool:
            return True

        def list_examples(self, **_: Any) -> list[SimpleNamespace]:
            return [stored(items[0], "u1"), stored(old_d02, "u2"), stored(old_x99, "u9")]

        def update_example(self, example_id: str, **kwargs: Any) -> None:
            calls["update"].append((example_id, kwargs["outputs"]["answer"]))

        def create_examples(self, **kwargs: Any) -> None:
            calls["create"].extend(ex["metadata"]["id"] for ex in kwargs["examples"])

        def delete_dataset(self, **_: Any) -> None:
            raise AssertionError("sync must never delete the dataset")

    monkeypatch.setenv("LANGSMITH_API_KEY", "test-not-a-real-key")
    monkeypatch.setattr("langsmith.Client", FakeClient)
    report = publish.sync_evals(path, "ds")
    assert calls == {"update": [("u2", "A2 new")], "create": ["d03"]}
    assert "1 updated, 1 added, 1 unchanged" in report
    assert "only in LangSmith (left as is): x99" in report


def test_sync_evals_updates_metadata_only_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An example whose question and answer match but whose metadata lacks a new key
    (``kind``) is still updated."""
    from types import SimpleNamespace

    from mops_copilot.synth import publish

    item = {
        "id": "d01",
        "slice": "docs",
        "kind": "direct",
        "question": "Q1?",
        "reference_answer": "A1",
        "source_ids": ["a"],
        "facts": {},
    }
    path = tmp_path / "evals.jsonl"
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    ex = publish._example(item)
    old = SimpleNamespace(
        id="u1", inputs=ex["inputs"], outputs=ex["outputs"], metadata={"id": "d01", "slice": "docs"}
    )
    updates: list[dict[str, Any]] = []

    class FakeClient:
        def has_dataset(self, **_: Any) -> bool:
            return True

        def list_examples(self, **_: Any) -> list[SimpleNamespace]:
            return [old]

        def update_example(self, example_id: str, **kwargs: Any) -> None:
            updates.append(kwargs["metadata"])

    monkeypatch.setenv("LANGSMITH_API_KEY", "test")
    monkeypatch.setattr("langsmith.Client", FakeClient)
    report = publish.sync_evals(path)
    assert updates == [{"id": "d01", "slice": "docs", "kind": "direct"}]
    assert report.startswith("mops-copilot-eval-v0: 1 updated, 0 added, 0 unchanged")


def test_sync_evals_ignores_and_keeps_langsmith_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keys LangSmith adds (dataset_split) neither trigger an update nor get dropped."""
    from types import SimpleNamespace

    from mops_copilot.synth import publish

    items = [
        {
            "id": i,
            "slice": "docs",
            "kind": "direct",
            "question": f"{i}?",
            "reference_answer": a,
            "source_ids": ["a"],
            "facts": {},
        }
        for i, a in (("d01", "A1"), ("d02", "A2 new"))
    ]
    path = tmp_path / "evals.jsonl"
    path.write_text("".join(json.dumps(it) + "\n" for it in items), encoding="utf-8")

    def stored(item: dict[str, Any], uid: str) -> SimpleNamespace:
        ex = publish._example(item)
        meta = {**ex["metadata"], "dataset_split": ["base"]}
        return SimpleNamespace(id=uid, inputs=ex["inputs"], outputs=ex["outputs"], metadata=meta)

    updates: list[dict[str, Any]] = []

    class FakeClient:
        def has_dataset(self, **_: Any) -> bool:
            return True

        def list_examples(self, **_: Any) -> list[SimpleNamespace]:
            return [stored(items[0], "u1"), stored({**items[1], "reference_answer": "A2"}, "u2")]

        def update_example(self, example_id: str, **kwargs: Any) -> None:
            updates.append(kwargs["metadata"])

    monkeypatch.setenv("LANGSMITH_API_KEY", "test")
    monkeypatch.setattr("langsmith.Client", FakeClient)
    report = publish.sync_evals(path)
    assert report.startswith("mops-copilot-eval-v0: 1 updated, 0 added, 1 unchanged")
    assert updates == [{"id": "d02", "slice": "docs", "kind": "direct", "dataset_split": ["base"]}]
