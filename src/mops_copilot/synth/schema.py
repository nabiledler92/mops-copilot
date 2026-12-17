"""Postgres schema for the synthetic world: one source of truth for column order and
types. ``sql/schema.sql`` is rendered from this, and a test keeps them in sync.

Public data lives in schema ``mops``. Answer keys live in ``mops_truth``, which the
copilot must never be given access to.
"""

from __future__ import annotations

PUBLIC = "mops"
TRUTH = "mops_truth"

# table -> [(column, postgres type)]; the first column is the primary key unless noted.
TABLES: dict[str, list[tuple[str, str]]] = {
    "campaigns": [
        ("campaign_id", "text"),
        ("name", "text"),
        ("channel", "text"),
        ("kind", "text"),
        ("start_date", "date"),
        ("end_date", "date"),
        ("status", "text"),
        ("owner", "text"),
        ("objective", "text"),
        ("audience", "text"),
        ("target_cpl_usd", "numeric(10,2)"),
        ("daily_budget_usd", "numeric(10,2)"),
    ],
    "ad_spend_daily": [
        ("date", "date"),
        ("campaign_id", "text"),
        ("channel", "text"),
        ("spend_usd", "numeric(12,2)"),
        ("impressions", "integer"),
        ("clicks", "integer"),
    ],
    "web_sessions_daily": [("date", "date"), ("channel", "text"), ("sessions", "integer")],
    "leads": [
        ("lead_id", "text"),
        ("created_date", "date"),
        ("contact_id", "text"),
        ("campaign_id", "text"),
        ("channel", "text"),
        ("utm_source", "text"),
        ("utm_medium", "text"),
        ("utm_campaign", "text"),
        ("status", "text"),
    ],
    "apollo_accounts": [
        ("account_id", "text"),
        ("name", "text"),
        ("domain", "text"),
        ("industry", "text"),
        ("employee_count", "integer"),
        ("country", "text"),
    ],
    "apollo_contacts": [
        ("contact_id", "text"),
        ("account_id", "text"),
        ("first_name", "text"),
        ("last_name", "text"),
        ("title", "text"),
        ("email", "text"),
        ("created_date", "date"),
        ("source", "text"),
    ],
    "apollo_sequences": [
        ("sequence_id", "text"),
        ("name", "text"),
        ("steps", "integer"),
        ("start_date", "date"),
        ("end_date", "date"),
        ("owner", "text"),
    ],
    "apollo_sequence_enrollments": [
        ("enrollment_id", "text"),
        ("sequence_id", "text"),
        ("contact_id", "text"),
        ("enrolled_date", "date"),
        ("steps_sent", "integer"),
        ("opened", "boolean"),
        ("replied", "boolean"),
        ("reply_date", "date"),
        ("meeting_booked", "boolean"),
        ("meeting_date", "date"),
    ],
    "webinar_registrations": [
        ("registration_id", "text"),
        ("campaign_id", "text"),
        ("contact_id", "text"),
        ("registered_date", "date"),
        ("source", "text"),
        ("attended", "boolean"),
    ],
    "pipedrive_organizations": [
        ("org_id", "text"),
        ("name", "text"),
        ("website", "text"),
        ("country", "text"),
    ],
    "pipedrive_persons": [
        ("person_id", "text"),
        ("org_id", "text"),
        ("name", "text"),
        ("email", "text"),
        ("job_title", "text"),
    ],
    "pipedrive_deals": [
        ("deal_id", "text"),
        ("title", "text"),
        ("org_id", "text"),
        ("person_id", "text"),
        ("value_usd", "numeric(12,2)"),
        ("stage", "text"),
        ("status", "text"),
        ("created_date", "date"),
        ("close_date", "date"),
        ("lost_reason", "text"),
        ("owner", "text"),
        ("source_channel", "text"),
        ("source_campaign_id", "text"),
        ("source_sequence_id", "text"),
    ],
    "docs": [
        ("doc_id", "text"),
        ("doc_type", "text"),
        ("title", "text"),
        ("date", "date"),
        ("author", "text"),
        ("campaign_ids", "text"),
        ("body", "text"),
    ],
}

TRUTH_TABLES: dict[str, list[tuple[str, str]]] = {
    "golden_accounts": [
        ("canonical_account_id", "text"),
        ("canonical_name", "text"),
        ("domain", "text"),
        ("industry", "text"),
        ("employee_count", "integer"),
        ("country", "text"),
    ],
    "golden_people": [
        ("canonical_person_id", "text"),
        ("first_name", "text"),
        ("last_name", "text"),
        ("email", "text"),
        ("title", "text"),
        ("canonical_account_id", "text"),
    ],
    "entity_crosswalk": [
        ("entity_type", "text"),
        ("source_system", "text"),
        ("source_id", "text"),
        ("canonical_id", "text"),
    ],
    "lead_attribution_truth": [
        ("lead_id", "text"),
        ("true_campaign_id", "text"),
        ("true_channel", "text"),
        ("recorded_channel", "text"),
    ],
}

# Tables without a single-column key.
COMPOSITE_KEYS = {
    "ad_spend_daily": ("date", "campaign_id"),
    "web_sessions_daily": ("date", "channel"),
    "entity_crosswalk": ("source_system", "source_id"),
}


def _create(schema: str, name: str, cols: list[tuple[str, str]]) -> str:
    key = COMPOSITE_KEYS.get(name, (cols[0][0],))
    body = ",\n".join(f"    {c} {t}" for c, t in cols)
    return (
        f"create table if not exists {schema}.{name} (\n{body},\n"
        f"    primary key ({', '.join(key)})\n);"
    )


def render_sql() -> str:
    parts = [
        "-- Generated from src/mops_copilot/synth/schema.py. Do not edit by hand.",
        f"create schema if not exists {PUBLIC};",
        f"create schema if not exists {TRUTH};",
        "",
    ]
    parts += [_create(PUBLIC, n, c) + "\n" for n, c in TABLES.items()]
    parts += ["-- Answer keys for the golden record work. Keep out of the copilot's reach.", ""]
    parts += [_create(TRUTH, n, c) + "\n" for n, c in TRUTH_TABLES.items()]
    return "\n".join(parts)
