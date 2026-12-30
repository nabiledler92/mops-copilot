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

# Functions that read files, sleep, signal other sessions or change settings.
# A function is blocked if its lower-cased name is in this set or starts with "pg_".
BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {"dblink", "dblink_exec", "lo_import", "lo_export", "set_config", "current_setting"}
)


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
    4. Every table it reads, in any FROM, JOIN, subquery or CTE body, is
       ``mops_views.<name>`` with ``<name>`` in ``allowed_views``. Names are
       compared lower-case. A bare name is allowed only when it is a CTE defined in
       the same query (``with x as (...) select * from x``). Anything else,
       including ``mops.leads``, ``mops_truth.*``, ``pg_catalog.*`` and an
       unqualified ``leads``, is rejected.
    5. No blocked function anywhere: a name in ``BLOCKED_FUNCTIONS``, or any name
       starting with ``pg_`` (``pg_sleep``, ``pg_read_file`` ...).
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
        a ``WITH`` is stored on the select itself, under ``tree.args.get("with_")``
        (sqlglot 27+ spells the key ``with_``; ``"with"`` returns ``None``).
      - ``tree.find_all(exp.Table)`` walks every table reference; ``t.db`` is the
        schema ("" if none) and ``t.name`` the table. CTE names:
        ``{cte.alias for cte in tree.find_all(exp.CTE)}``.
      - ``tree.find(exp.Into)``, ``tree.find(exp.Lock)``.
      - Functions: ``tree.find_all(exp.Anonymous)`` for ones sqlglot doesn't know
        (use ``f.name``), and ``tree.find_all(exp.Func)`` with ``f.sql_name()``
        for ones it does.
      - ``tree.args.get("limit")``; ``tree.limit(n, copy=False)`` sets it.
    """
    raise NotImplementedError("write check_sql: see the docstring")
