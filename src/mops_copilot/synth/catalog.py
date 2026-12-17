"""Fixed facts about the made-up company: team, campaigns, sequences and the
stories planted in the data. Generated numbers vary with the seed; these do not."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

COMPANY = "Halvard Analytics"
PRODUCT = "Halvard Revenue Platform"
START = date(2026, 4, 1)
END = date(2026, 10, 31)

TEAM = {
    "maya": ("Maya Okafor", "Head of Marketing"),
    "daniel": ("Daniel Reyes", "Demand Generation Manager"),
    "lena": ("Lena Fischer", "Marketing Operations Manager"),
    "sam": ("Sam Whitfield", "Content and Events Lead"),
    "arjun": ("Arjun Mehta", "SDR Manager"),
    "chloe": ("Chloe Bennett", "Partner Marketing Manager"),
}


def person(key: str) -> str:
    return TEAM[key][0]


@dataclass(frozen=True)
class Campaign:
    campaign_id: str
    name: str
    channel: str  # channel the campaign's own leads are attributed to
    kind: str  # paid_media | event | email | partner
    start: date
    end: date
    owner: str  # TEAM key
    objective: str
    audience: str
    target_cpl: float | None  # USD; None when CPL is not the goal
    daily_budget: float  # USD per day of paid spend (0 for unpaid)
    cpc: float = 0.0
    ctr: float = 0.0
    cvr: float = 0.0  # click -> lead
    spend_channel: str = ""  # channel the spend is booked under, if any


# --- Story 1: LinkedIn Retargeting (C02) is paused on 6 Oct after its refreshed
# creative fails LinkedIn's ad review; its $400/day moves into Prospecting (C01),
# whose leads cost far more. Spend stays flat, leads fall, CPL rises in October.
RETARGETING_PAUSE = date(2026, 10, 6)
REALLOCATED_BUDGET = 400.0

# --- Story 2: a tag manager change strips UTM parameters on the demo form redirect
# from 8 to 21 July. Google leads in that window land as "direct" with no campaign,
# so Google Search CPL looks inflated in July. Fixed 22 July, never backfilled.
UTM_BUG_START = date(2026, 7, 8)
UTM_BUG_END = date(2026, 7, 21)

# --- Story 5: the Meta lookalike test was planned to 30 June but stopped on 16 June.
META_PLANNED_END = date(2026, 6, 30)

CAMPAIGNS: list[Campaign] = [
    Campaign(
        "C01",
        "LinkedIn Prospecting - Ops Leaders",
        "linkedin",
        "paid_media",
        START,
        END,
        "daniel",
        "Generate net-new leads from revenue and marketing operations leaders.",
        "Directors and VPs of RevOps, Marketing Ops and Sales Ops at 200-5,000 employee "
        "B2B software companies in North America and Europe.",
        220.0,
        600.0,
        cpc=9.0,
        ctr=0.006,
        cvr=0.035,
        spend_channel="linkedin",
    ),
    Campaign(
        "C02",
        "LinkedIn Retargeting - Site Visitors",
        "linkedin",
        "paid_media",
        START,
        date(2026, 10, 5),
        "daniel",  # last day live; paused 6 Oct
        "Convert recent website visitors who have not yet requested a demo.",
        "Visitors to pricing, product and case-study pages in the last 90 days.",
        90.0,
        400.0,
        cpc=6.5,
        ctr=0.011,
        cvr=0.09,
        spend_channel="linkedin",
    ),
    Campaign(
        "C03",
        "Google Search - Brand",
        "google_search",
        "paid_media",
        START,
        END,
        "daniel",
        "Capture people already searching for Halvard by name.",
        "Searches containing 'halvard' and product-name variants.",
        40.0,
        150.0,
        cpc=3.2,
        ctr=0.08,
        cvr=0.12,
        spend_channel="google_search",
    ),
    Campaign(
        "C04",
        "Google Search - Non-brand",
        "google_search",
        "paid_media",
        START,
        END,
        "daniel",
        "Capture category demand for revenue attribution and pipeline analytics.",
        "Searches for 'pipeline attribution software', 'revenue analytics' and related terms.",
        180.0,
        350.0,
        cpc=7.5,
        ctr=0.035,
        cvr=0.045,
        spend_channel="google_search",
    ),
    Campaign(
        "C05",
        "Meta Lookalike Test",
        "meta",
        "paid_media",
        date(2026, 5, 6),
        date(2026, 6, 16),
        "daniel",
        "Test whether Meta lookalike audiences can produce leads below the target CPL.",
        "1% lookalike of closed-won customer contacts, US and UK.",
        150.0,
        250.0,
        cpc=2.1,
        ctr=0.009,
        cvr=0.008,
        spend_channel="meta",
    ),
    Campaign(
        "C06",
        "Webinar - Fixing Pipeline Attribution",
        "webinar",
        "event",
        date(2026, 8, 20),
        date(2026, 9, 17),
        "sam",
        "Drive 350 registrations for the 17 September live webinar and book follow-up "
        "meetings with attendees.",
        "Existing newsletter subscribers plus LinkedIn-promoted RevOps audiences.",
        None,
        120.0,
        cpc=5.5,
        ctr=0.007,
        cvr=0.0,
        spend_channel="linkedin",
    ),
    Campaign(
        "C07",
        "Webinar - Marketing Data 101",
        "webinar",
        "event",
        date(2026, 5, 14),
        date(2026, 6, 11),
        "sam",
        "Drive 300 registrations for the 11 June live webinar.",
        "Existing newsletter subscribers plus LinkedIn-promoted marketing audiences.",
        None,
        150.0,
        cpc=5.5,
        ctr=0.007,
        cvr=0.0,
        spend_channel="linkedin",
    ),
    Campaign(
        "C08",
        "Email - Monthly Newsletter",
        "email",
        "email",
        START,
        END,
        "sam",
        "Nurture the house list and turn subscribers into demo requests.",
        "All opted-in subscribers.",
        None,
        0.0,
    ),
    Campaign(
        "C09",
        "Partner Co-marketing - Brightlane",
        "partner",
        "partner",
        date(2026, 7, 1),
        date(2026, 8, 31),
        "chloe",
        "Reach Brightlane's CRM-admin audience through a co-branded guide and two "
        "newsletter placements.",
        "Brightlane customers and newsletter readers in CRM administration roles.",
        175.0,
        12000.0 / 62.0,
        spend_channel="partner",
    ),
]
CAMPAIGN_BY_ID = {c.campaign_id: c for c in CAMPAIGNS}
PAID_MEDIA = [c.campaign_id for c in CAMPAIGNS if c.kind in ("paid_media", "partner")]


# Webinar events
@dataclass(frozen=True)
class Webinar:
    event_date: date
    goal: int
    reminders: int
    title: str
    speaker: str


WEBINARS = {
    "C06": Webinar(
        date(2026, 9, 17),
        350,
        3,
        "Fixing Pipeline Attribution",
        "a guest RevOps leader from a customer team",
    ),
    "C07": Webinar(
        date(2026, 6, 11), 300, 1, "Marketing Data 101", "Halvard's own product marketer"
    ),
}


@dataclass(frozen=True)
class Sequence:
    sequence_id: str
    name: str
    steps: int
    start: date
    end: date
    owner: str
    reply_rate: float  # generator parameter, not a reported fact


# --- Story 4: from 1 July the SDR team A/B tests a short 4-step sequence (S02)
# against the long-running 7-step one (S01); the short one gets more replies.
# --- Story 3 (part): attendees of the September webinar get S03.
SEQUENCES = [
    Sequence("S01", "Ops leaders - 7 steps", 7, START, END, "arjun", 0.048),
    Sequence("S02", "Ops leaders - 4 steps (short)", 4, date(2026, 7, 1), END, "arjun", 0.088),
    Sequence(
        "S03",
        "Webinar follow-up - Fixing Pipeline Attribution",
        3,
        date(2026, 9, 18),
        date(2026, 10, 15),
        "arjun",
        0.17,
    ),
]
SEQUENCE_BY_ID = {s.sequence_id: s for s in SEQUENCES}

DEAL_STAGES = ["Qualified", "Demo", "Proposal", "Negotiation"]
