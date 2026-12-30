"""The guard between the model's SQL and the database (phase 4).

The text-to-SQL tool asks Claude for a query, then runs it only if ``check_sql``
accepts it. ``check_sql`` is the first of three guards; the other two are a
database role that can only read ``mops_views`` and a read-only transaction with a
statement timeout. Any one of them should be enough on its own.

You write ``check_sql``. The contract is its docstring, and
``tests/agent/test_sql_checker.py`` is the acceptance test.
"""

from __future__ import annotations

import sqlglot  # noqa: F401  (for check_sql, once written)
from sqlglot import expressions as exp  # noqa: F401

VIEW_SCHEMA = "mops_views"

# Keep in step with sql/views.sql (a test checks this).
ALLOWED_VIEWS: frozenset[str] = frozenset(
    {
        "campaigns",
        "ad_spend_daily",
        "web_sessions_daily",
        "leads",
        "webinar_registrations",
        "sequences",
        "sequence_enrollments",
        "organizations",
        "deals",
    }
)

DEFAULT_ROW_LIMIT = 200

# Functions that read files or large objects, sleep, signal other sessions, change
# settings, report on the server, or run SQL passed to them as a string (which
# would get past rule 4). A function is blocked if its lower-cased name is in this
# set or starts with one of BLOCKED_PREFIXES. sqlglot renames some functions: it
# reads ``version()`` as ``CURRENT_VERSION``, so both names are listed.
BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        # run another database or a SQL string
        "dblink",
        "dblink_exec",
        "query_to_xml",
        "query_to_xmlschema",
        "query_to_xml_and_xmlschema",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "table_to_xml",
        "table_to_xmlschema",
        "table_to_xml_and_xmlschema",
        "schema_to_xml",
        "database_to_xml",
        # settings
        "set_config",
        "current_setting",
        # who and where the server is
        "version",
        "current_version",
        "current_user",
        "session_user",
        "inet_server_addr",
        "inet_server_port",
    }
)
BLOCKED_PREFIXES: tuple[str, ...] = ("pg_", "lo_")


class SQLRejected(ValueError):
    """The query is not one the copilot may run. The message says why, for the model."""


def check_sql(
    sql: str,
    allowed_views: frozenset[str] = ALLOWED_VIEWS,
    row_limit: int = DEFAULT_ROW_LIMIT,
) -> str:
    """Return a safe version of ``sql`` to run, or raise ``SQLRejected``.

    Rules, in the order to check them:

    1. ``row_limit`` must be at least 1, or raise ``ValueError`` (a caller bug, not
       the model's).
    2. Exactly one statement. Empty input, text that doesn't parse as Postgres, or
       two statements (``select 1; drop table x``) are rejected.
    3. That statement is a query: a ``SELECT``, a ``UNION``/``INTERSECT``/``EXCEPT``
       of selects, or either of those under ``WITH``. Anything else (``INSERT``,
       ``UPDATE``, ``DELETE``, ``DROP``, ``CREATE``, ``ALTER``, ``TRUNCATE``,
       ``COPY``, ``GRANT``, ``SET`` ...) is rejected. So are ``SELECT ... INTO``
       (it creates a table) and ``FOR UPDATE`` / ``FOR SHARE`` (they take locks).
       Checking the top of the tree is not enough: Postgres runs an ``INSERT``,
       ``UPDATE``, ``DELETE`` or ``MERGE`` inside a ``WITH`` even when the outer
       statement is a ``SELECT``
       (``with d as (delete from mops_views.leads returning *) select * from d``),
       so reject any of those anywhere in the tree.
    4. Every table it reads, in any FROM, JOIN, subquery or CTE body, is
       ``mops_views.<name>`` with ``<name>`` in ``allowed_views``. Names are
       compared lower-case. A bare name is allowed only when it is a CTE defined in
       the same query (``with x as (...) select * from x``). Anything else,
       including ``mops.leads``, ``mops_truth.*``, ``pg_catalog.*`` and an
       unqualified ``leads``, is rejected. This rule only sees tables written as
       tables: SQL inside a string literal is never parsed, which is why rule 5
       blocks the functions that run a string as SQL.
    5. No blocked function anywhere: a name in ``BLOCKED_FUNCTIONS`` or one that
       starts with a prefix in ``BLOCKED_PREFIXES``. That covers functions that
       run SQL from a string (``query_to_xml('select * from mops.leads', ...)``,
       ``dblink``), large objects (``lo_get``, ``lo_import`` ...), ``pg_sleep``,
       ``pg_read_file`` and the rest of ``pg_*``, settings, and functions that
       report on the server (``version()``, ``current_user``, ``session_user``).
    6. The outermost query returns at most ``row_limit`` rows: add
       ``LIMIT row_limit`` if it has none, lower a larger literal limit to
       ``row_limit``, keep a smaller one. A limit that isn't a plain integer
       (``LIMIT ALL``, ``LIMIT (select ...)``) is replaced with ``row_limit``.

    Return the query as Postgres SQL (``tree.sql(dialect="postgres")``), so what
    runs is exactly what was checked.

    Hints (sqlglot):
      - ``sqlglot.parse(sql, read="postgres")`` gives a list of trees; it raises
        ``sqlglot.errors.ParseError`` on bad SQL. Drop ``None`` entries.
      - ``isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except))``;
        a ``WITH`` is stored on the select itself, under ``tree.args.get("with_")``.
      - ``tree.find_all(exp.Table)`` walks every table reference; ``t.db`` is the
        schema ("" if none) and ``t.name`` the table. CTE names:
        ``{cte.alias for cte in tree.find_all(exp.CTE)}``.
      - ``tree.find(exp.Into)``, ``tree.find(exp.Lock)``.
      - ``tree.find(exp.Insert, exp.Update, exp.Delete, exp.Merge)`` finds a
        data-modifying statement at any depth, including inside a CTE.
      - Functions: ``tree.find_all(exp.Func)`` walks every call. For ones sqlglot
        doesn't know (``isinstance(f, exp.Anonymous)``) the name is ``f.name``;
        for ones it does, ``f.sql_name()`` (``CURRENT_USER``, ``CURRENT_VERSION``).
        Lower-case it before comparing.
      - ``tree.args.get("limit")``; ``tree.limit(n, copy=False)`` sets it.
    """
    raise NotImplementedError("write check_sql: see the docstring")
