from __future__ import annotations

import re
from pathlib import Path

from mops_copilot.agent.sql_checker import ALLOWED_VIEWS


def test_allowed_views_match_views_sql() -> None:
    """The checker's allow-list and sql/views.sql must name the same views."""
    text = (Path(__file__).parents[2] / "sql" / "views.sql").read_text()
    created = set(re.findall(r"create or replace view mops_views\.(\w+)", text))
    assert created == ALLOWED_VIEWS
