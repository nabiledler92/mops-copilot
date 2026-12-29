-- Read-only views the copilot's text-to-SQL tool may query (phase 4).
-- The SQL checker (src/mops_copilot/agent/sql_checker.py) allows these and nothing else.
-- Left out on purpose: people's names and emails (apollo_contacts, pipedrive_persons),
-- the docs (the RAG tool covers them) and every mops_truth answer key.
create schema if not exists mops_views;

create or replace view mops_views.campaigns as
    select campaign_id, name, channel, kind, start_date, end_date, status, owner,
           objective, audience, target_cpl_usd, daily_budget_usd
    from mops.campaigns;

create or replace view mops_views.ad_spend_daily as
    select date, campaign_id, channel, spend_usd, impressions, clicks
    from mops.ad_spend_daily;

create or replace view mops_views.web_sessions_daily as
    select date, channel, sessions
    from mops.web_sessions_daily;

create or replace view mops_views.leads as
    select lead_id, created_date, contact_id, campaign_id, channel,
           utm_source, utm_medium, utm_campaign, status
    from mops.leads;

create or replace view mops_views.webinar_registrations as
    select registration_id, campaign_id, contact_id, registered_date, source, attended
    from mops.webinar_registrations;

create or replace view mops_views.sequences as
    select sequence_id, name, steps, start_date, end_date, owner
    from mops.apollo_sequences;

create or replace view mops_views.sequence_enrollments as
    select enrollment_id, sequence_id, contact_id, enrolled_date, steps_sent,
           opened, replied, reply_date, meeting_booked, meeting_date
    from mops.apollo_sequence_enrollments;

create or replace view mops_views.organizations as
    select org_id, name, country
    from mops.pipedrive_organizations;

create or replace view mops_views.deals as
    select deal_id, title, org_id, value_usd, stage, status, created_date, close_date,
           lost_reason, owner, source_channel, source_campaign_id, source_sequence_id
    from mops.pipedrive_deals;
