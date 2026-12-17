-- Generated from src/mops_copilot/synth/schema.py. Do not edit by hand.
create schema if not exists mops;
create schema if not exists mops_truth;

create table if not exists mops.campaigns (
    campaign_id text,
    name text,
    channel text,
    kind text,
    start_date date,
    end_date date,
    status text,
    owner text,
    objective text,
    audience text,
    target_cpl_usd numeric(10,2),
    daily_budget_usd numeric(10,2),
    primary key (campaign_id)
);

create table if not exists mops.ad_spend_daily (
    date date,
    campaign_id text,
    channel text,
    spend_usd numeric(12,2),
    impressions integer,
    clicks integer,
    primary key (date, campaign_id)
);

create table if not exists mops.web_sessions_daily (
    date date,
    channel text,
    sessions integer,
    primary key (date, channel)
);

create table if not exists mops.leads (
    lead_id text,
    created_date date,
    contact_id text,
    campaign_id text,
    channel text,
    utm_source text,
    utm_medium text,
    utm_campaign text,
    status text,
    primary key (lead_id)
);

create table if not exists mops.apollo_accounts (
    account_id text,
    name text,
    domain text,
    industry text,
    employee_count integer,
    country text,
    primary key (account_id)
);

create table if not exists mops.apollo_contacts (
    contact_id text,
    account_id text,
    first_name text,
    last_name text,
    title text,
    email text,
    created_date date,
    source text,
    primary key (contact_id)
);

create table if not exists mops.apollo_sequences (
    sequence_id text,
    name text,
    steps integer,
    start_date date,
    end_date date,
    owner text,
    primary key (sequence_id)
);

create table if not exists mops.apollo_sequence_enrollments (
    enrollment_id text,
    sequence_id text,
    contact_id text,
    enrolled_date date,
    steps_sent integer,
    opened boolean,
    replied boolean,
    reply_date date,
    meeting_booked boolean,
    meeting_date date,
    primary key (enrollment_id)
);

create table if not exists mops.webinar_registrations (
    registration_id text,
    campaign_id text,
    contact_id text,
    registered_date date,
    source text,
    attended boolean,
    primary key (registration_id)
);

create table if not exists mops.pipedrive_organizations (
    org_id text,
    name text,
    website text,
    country text,
    primary key (org_id)
);

create table if not exists mops.pipedrive_persons (
    person_id text,
    org_id text,
    name text,
    email text,
    job_title text,
    primary key (person_id)
);

create table if not exists mops.pipedrive_deals (
    deal_id text,
    title text,
    org_id text,
    person_id text,
    value_usd numeric(12,2),
    stage text,
    status text,
    created_date date,
    close_date date,
    lost_reason text,
    owner text,
    source_channel text,
    source_campaign_id text,
    source_sequence_id text,
    primary key (deal_id)
);

create table if not exists mops.docs (
    doc_id text,
    doc_type text,
    title text,
    date date,
    author text,
    campaign_ids text,
    body text,
    primary key (doc_id)
);

-- Answer keys for the golden record work. Keep out of the copilot's reach.

create table if not exists mops_truth.golden_accounts (
    canonical_account_id text,
    canonical_name text,
    domain text,
    industry text,
    employee_count integer,
    country text,
    primary key (canonical_account_id)
);

create table if not exists mops_truth.golden_people (
    canonical_person_id text,
    first_name text,
    last_name text,
    email text,
    title text,
    canonical_account_id text,
    primary key (canonical_person_id)
);

create table if not exists mops_truth.entity_crosswalk (
    entity_type text,
    source_system text,
    source_id text,
    canonical_id text,
    primary key (source_system, source_id)
);

create table if not exists mops_truth.lead_attribution_truth (
    lead_id text,
    true_campaign_id text,
    true_channel text,
    recorded_channel text,
    primary key (lead_id)
);
