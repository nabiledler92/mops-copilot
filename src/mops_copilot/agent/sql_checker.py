"""The guard between the model's SQL and the database (phase 4).

The text-to-SQL tool asks Claude for a query, then runs it only if ``check_sql``
accepts it. ``check_sql`` is the first of three guards; the other two are a
database role that can only read ``mops_views`` and a read-only transaction with a
statement timeout. Any one of them should be enough on its own.

You write ``check_sql``. The contract is its docstring, and
``tests/agent/test_sql_checker.py`` is the acceptance test.
"""

from __future__ import annotations

import sqlglot
from sqlglot import expressions as exp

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
    # Rule 1: a bad row_limit is the caller's bug, so ValueError, not SQLRejected.
    if row_limit < 1:
        raise ValueError(f"row_limit must be at least 1, got {row_limit}")
    # Rule 2: parse, and require exactly one statement.
    try:
        parsed = sqlglot.parse(sql, read="postgres")
    except sqlglot.errors.ParseError as e:
        raise SQLRejected(f"could not parse the query as Postgres SQL: {e}") from e

    statements = [tree for tree in parsed if tree is not None]
    if len(statements) != 1:
        raise SQLRejected(f"expected exactly one SQL statement, got {len(statements)}")
    tree = statements[0]
    # Rules 3 to 6 go here, each checking `tree`.
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise SQLRejected(f"only SELECT queries may run, not {tree.key.upper()}")
    if tree.find(exp.Insert, exp.Update, exp.Delete, exp.Merge):
        raise SQLRejected("the query changes data (INSERT, UPDATE, DELETE or MERGE inside it)")
    if tree.find(exp.Into):
        raise SQLRejected("SELECT ... INTO creates a table and is not allowed")
    if tree.find(exp.Lock):
        raise SQLRejected("FOR UPDATE / FOR SHARE takes locks and is not allowed")
    # Rule 4: only mops_views.<allowed view>, or a CTE defined in this query.
    allowed = {name.lower() for name in allowed_views}
    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        schema = table.db.lower()
        name = table.name.lower()
        if not schema and not table.catalog and name in cte_names:
            continue  # a reference to a CTE from this same query
        if table.catalog or schema != VIEW_SCHEMA or name not in allowed:
            shown = ".".join(p for p in (table.catalog, table.db, table.name) if p)
            raise SQLRejected(
                f"{shown or table.sql()} is not an allowed view; "
                f"query only {VIEW_SCHEMA}.<view>, one of: {', '.join(sorted(allowed))}"
            )
    # Rule 5: no blocked functions anywhere in the query.
    for func in tree.find_all(exp.Func):
        if isinstance(func, exp.Anonymous):
            name = func.name.lower()  # a function sqlglot doesn't know, e.g. pg_sleep
        else:
            name = func.name.lower() if isinstance(func, exp.Anonymous) else func.sql_name().lower()
        if name in BLOCKED_FUNCTIONS or name.startswith(BLOCKED_PREFIXES):
            raise SQLRejected(f"the function {name}() is not allowed in copilot queries")
    # Rule 6: the outermost query returns at most row_limit rows.
    limit = tree.args.get("limit")
    current = None
    if limit is not None:
        value = limit.expression
        if isinstance(value, exp.Literal) and value.is_int:
            current = int(value.this)
    tree.limit(row_limit if current is None else min(current, row_limit), copy=False)

    return tree.sql(dialect="postgres")
