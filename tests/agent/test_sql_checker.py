"""Acceptance tests for ``check_sql`` (see its docstring).

Marked xfail while ``check_sql`` raises NotImplementedError; delete ``pytestmark``
once they pass.
"""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import expressions as exp

from mops_copilot.agent.sql_checker import SQLRejected, check_sql

pytestmark = pytest.mark.xfail(raises=NotImplementedError, reason="check_sql not written yet")


def limit_of(sql: str) -> int | None:
    tree = sqlglot.parse_one(sql, read="postgres")
    limit = tree.args.get("limit")
    if limit is None:
        return None
    return int(limit.expression.this)


def tables_of(sql: str) -> set[str]:
    tree = sqlglot.parse_one(sql, read="postgres")
    return {f"{t.db}.{t.name}" if t.db else t.name for t in tree.find_all(exp.Table)}


# Accepted queries


def test_simple_select_gets_the_default_limit() -> None:
    out = check_sql("select channel, sum(spend_usd) from mops_views.ad_spend_daily group by 1")
    assert limit_of(out) == 200
    assert tables_of(out) == {"mops_views.ad_spend_daily"}


def test_smaller_limit_is_kept() -> None:
    assert limit_of(check_sql("select * from mops_views.leads limit 10")) == 10


def test_larger_limit_is_lowered() -> None:
    assert limit_of(check_sql("select * from mops_views.leads limit 5000")) == 200


def test_row_limit_argument() -> None:
    assert limit_of(check_sql("select * from mops_views.leads", row_limit=25)) == 25


def test_limit_all_is_replaced() -> None:
    assert limit_of(check_sql("select * from mops_views.leads limit all")) == 200


def test_join_of_two_views() -> None:
    sql = """
        select c.name, count(*) from mops_views.leads l
        join mops_views.campaigns c on c.campaign_id = l.campaign_id
        group by c.name
    """
    out = check_sql(sql)
    assert tables_of(out) == {"mops_views.leads", "mops_views.campaigns"}


def test_cte_names_are_allowed() -> None:
    sql = """
        with oct as (
            select * from mops_views.ad_spend_daily where date >= '2026-10-01'
        )
        select channel, sum(spend_usd) from oct group by channel
    """
    assert limit_of(check_sql(sql)) == 200


def test_union_of_views() -> None:
    sql = (
        "select campaign_id from mops_views.leads"
        " union select campaign_id from mops_views.campaigns"
    )
    assert limit_of(check_sql(sql)) == 200


def test_view_names_are_case_insensitive() -> None:
    check_sql("SELECT * FROM MOPS_VIEWS.Deals")


def test_subquery_in_where() -> None:
    check_sql(
        "select * from mops_views.deals"
        " where org_id in (select org_id from mops_views.organizations)"
    )


def test_output_is_postgres_sql_that_parses() -> None:
    out = check_sql("select   count(*)   from mops_views.deals where status = 'won'")
    assert sqlglot.parse_one(out, read="postgres") is not None


# Rejected queries


@pytest.mark.parametrize(
    "sql",
    [
        "insert into mops_views.leads (lead_id) values ('x')",
        "update mops_views.deals set value_usd = 0",
        "delete from mops_views.leads",
        "drop table mops.leads",
        "create table x as select * from mops_views.leads",
        "alter table mops.leads add column y text",
        "truncate mops.leads",
        "grant select on mops.leads to public",
        "copy mops.leads to '/tmp/out.csv'",
        "set statement_timeout = 0",
    ],
)
def test_rejects_anything_but_a_query(sql: str) -> None:
    with pytest.raises(SQLRejected):
        check_sql(sql)


def test_rejects_two_statements() -> None:
    with pytest.raises(SQLRejected):
        check_sql("select * from mops_views.leads; drop table mops.leads")


@pytest.mark.parametrize("sql", ["", "   ", "-- just a comment", "select from where"])
def test_rejects_empty_or_unparseable(sql: str) -> None:
    with pytest.raises(SQLRejected):
        check_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "select * from mops.leads",
        "select * from mops_truth.lead_attribution_truth",
        "select * from leads",
        "select * from mops_views.apollo_contacts",
        "select * from pg_catalog.pg_tables",
        "select * from information_schema.tables",
        "select * from mops_views.leads l join mops.pipedrive_persons p on true",
        "select * from mops_views.deals"
        " where org_id in (select org_id from mops.pipedrive_organizations)",
        "with x as (select * from mops_truth.golden_people) select * from x",
    ],
)
def test_rejects_tables_outside_the_views(sql: str) -> None:
    with pytest.raises(SQLRejected):
        check_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "select pg_sleep(10)",
        "select pg_read_file('/etc/passwd')",
        "select * from mops_views.leads where pg_terminate_backend(1)",
        "select set_config('statement_timeout', '0', false)",
        "select * from dblink('host=x', 'select 1') as t(a int)",
    ],
)
def test_rejects_blocked_functions(sql: str) -> None:
    with pytest.raises(SQLRejected):
        check_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "with d as (delete from mops_views.leads returning *) select * from d",
        "with u as (update mops_views.deals set value_usd = 0 returning *) select * from u",
        "with i as (insert into mops_views.leads (lead_id) values ('x') returning *)"
        " select * from i",
    ],
)
def test_rejects_data_changes_inside_with(sql: str) -> None:
    """Rule 3: Postgres runs these even though the outer statement is a SELECT."""
    with pytest.raises(SQLRejected):
        check_sql(sql)


def test_rejects_sql_run_from_a_string() -> None:
    """Rules 4 and 5: the string is never parsed, so mops.leads is not seen as a table."""
    with pytest.raises(SQLRejected):
        check_sql("select query_to_xml('select * from mops.leads', true, true, '')")


def test_rejects_large_object_functions() -> None:
    """Rule 5: every lo_* function, not only lo_import and lo_export."""
    with pytest.raises(SQLRejected):
        check_sql("select lo_get(1)")


@pytest.mark.parametrize("sql", ["select version()", "select current_user", "select session_user"])
def test_rejects_server_details(sql: str) -> None:
    """Rule 5: sqlglot reads these as CURRENT_VERSION, CURRENT_USER and SESSION_USER."""
    with pytest.raises(SQLRejected):
        check_sql(sql)


def test_rejects_select_into() -> None:
    with pytest.raises(SQLRejected):
        check_sql("select * into new_table from mops_views.leads")


def test_rejects_locking_selects() -> None:
    with pytest.raises(SQLRejected):
        check_sql("select * from mops_views.deals for update")


def test_rejection_says_why() -> None:
    with pytest.raises(SQLRejected, match=r"mops\.leads"):
        check_sql("select * from mops.leads")


def test_row_limit_must_be_positive() -> None:
    with pytest.raises(ValueError):
        check_sql("select * from mops_views.leads", row_limit=0)
