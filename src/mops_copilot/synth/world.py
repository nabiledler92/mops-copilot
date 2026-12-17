"""Generate the synthetic tables from a seed.

The public tables imitate what a marketing team would have: ad platforms, web
analytics, an Apollo-style prospecting tool and a Pipedrive-style CRM. The answer
keys (which records are really the same company or person, and the true source of
leads hit by the July tracking bug) are kept apart in ``World.truth`` so they can
score the golden record work later without leaking into the copilot.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from mops_copilot.synth import catalog as cat

Row = dict[str, Any]

PREFIXES = [
    "Lumen",
    "Northgate",
    "Corvid",
    "Tessera",
    "Brightwater",
    "Kestrel",
    "Halcyon",
    "Ironleaf",
    "Marlow",
    "Quarry",
    "Sable",
    "Tidewell",
    "Vantor",
    "Wexford",
    "Alder",
    "Bramble",
    "Cobalt",
    "Driftwood",
    "Ember",
    "Fairhaven",
    "Granite",
    "Harbor",
    "Juniper",
    "Larch",
    "Meridian",
    "Nimbus",
    "Oakridge",
    "Pinecrest",
    "Redwood",
    "Summit",
    "Thistle",
    "Upland",
    "Verity",
    "Willow",
    "Yarrow",
    "Zephyr",
    "Aster",
    "Beacon",
    "Cinder",
    "Delta",
]
SUFFIXES = {
    "Freight": "Logistics",
    "Logistics": "Logistics",
    "Health": "Healthcare",
    "Bio": "Healthcare",
    "Software": "Software",
    "Analytics": "Software",
    "Labs": "Software",
    "Systems": "Software",
    "Cloud": "Software",
    "Data": "Software",
    "Networks": "Telecommunications",
    "Robotics": "Manufacturing",
    "Payments": "Financial Services",
    "Capital": "Financial Services",
    "Learning": "Education",
    "Security": "Software",
    "Energy": "Energy",
    "Foods": "Consumer Goods",
    "Retail": "Retail",
    "Media": "Media",
}
COUNTRIES = [
    ("United States", 0.55),
    ("United Kingdom", 0.15),
    ("Canada", 0.1),
    ("Germany", 0.1),
    ("Netherlands", 0.05),
    ("Ireland", 0.05),
]
EMPLOYEE_BANDS = [60, 120, 250, 400, 750, 1200, 2500, 4800]

FIRST_NAMES = [
    "Robert",
    "William",
    "Katherine",
    "Elizabeth",
    "Michael",
    "Jennifer",
    "Daniel",
    "Alexander",
    "Christopher",
    "Margaret",
    "Samuel",
    "Jonathan",
    "Victoria",
    "Nicholas",
    "Rebecca",
    "Matthew",
    "Patricia",
    "Andrew",
    "Joseph",
    "Thomas",
    "Aisha",
    "Hiro",
    "Ingrid",
    "Mateo",
    "Noor",
    "Olga",
    "Ravi",
    "Sofia",
    "Tariq",
    "Yuki",
    "Zara",
    "Lucas",
    "Amara",
    "Bianca",
    "Connor",
    "Dmitri",
    "Esther",
    "Felix",
    "Gemma",
    "Hamza",
    "Isla",
    "Jonas",
    "Kofi",
    "Leah",
    "Marco",
    "Nadia",
    "Oscar",
    "Priyanka",
    "Quentin",
    "Rosa",
]
LAST_NAMES = [
    "Anderson",
    "Baker",
    "Castillo",
    "Dubois",
    "Eriksen",
    "Fernandes",
    "Gallagher",
    "Hoffmann",
    "Ibrahim",
    "Jansen",
    "Kowalski",
    "Lindqvist",
    "Moreau",
    "Nakamura",
    "O'Brien",
    "Petrov",
    "Quinn",
    "Rossi",
    "Schneider",
    "Tanaka",
    "Underwood",
    "Varga",
    "Walsh",
    "Xu",
    "Yilmaz",
    "Zimmerman",
    "Adeyemi",
    "Bergstrom",
    "Chen",
    "Delgado",
    "Evans",
    "Fischer",
    "Gupta",
    "Haddad",
    "Iversen",
    "Jovanovic",
    "Kim",
    "Larsen",
    "Murphy",
    "Novak",
    "Okonkwo",
    "Park",
    "Reyes",
    "Sato",
    "Thompson",
    "Ueda",
    "Vasquez",
    "Weber",
    "Young",
    "Zhang",
]
NICKNAMES = {
    "Robert": "Bob",
    "William": "Bill",
    "Katherine": "Kate",
    "Elizabeth": "Liz",
    "Michael": "Mike",
    "Jennifer": "Jen",
    "Daniel": "Dan",
    "Alexander": "Alex",
    "Christopher": "Chris",
    "Margaret": "Maggie",
    "Samuel": "Sam",
    "Jonathan": "Jon",
    "Victoria": "Tori",
    "Nicholas": "Nick",
    "Rebecca": "Becca",
    "Matthew": "Matt",
    "Patricia": "Trish",
    "Andrew": "Andy",
    "Joseph": "Joe",
    "Thomas": "Tom",
}
TITLES = [
    "VP Revenue Operations",
    "Director of Marketing Operations",
    "Head of Sales Operations",
    "Revenue Operations Manager",
    "Marketing Operations Manager",
    "CRM Administrator",
    "VP Marketing",
    "Director of Demand Generation",
    "Chief Revenue Officer",
    "Business Systems Analyst",
]
ACCOUNT_EXECS = ["Priya Shah", "Tom Ellis", "Grace Lin"]
LOST_REASONS = ["No budget", "Chose a competitor", "No decision", "Bad timing"]

# Chance a sales-qualified lead from each source becomes a won deal.
WIN_RATE = {
    "C01": 0.22,
    "C02": 0.27,
    "C03": 0.30,
    "C04": 0.20,
    "C05": 0.10,
    "C06": 0.38,
    "C07": 0.30,
    "C08": 0.22,
    "C09": 0.25,
    "organic": 0.28,
    "direct": 0.25,
    "outbound": 0.18,
}
SQL_RATE = {
    "C01": 0.22,
    "C02": 0.18,
    "C03": 0.25,
    "C04": 0.15,
    "C05": 0.05,
    "C06": 0.30,
    "C07": 0.22,
    "C08": 0.15,
    "C09": 0.20,
    "organic": 0.20,
    "direct": 0.20,
}


@dataclass
class World:
    seed: int
    tables: dict[str, list[Row]] = field(default_factory=dict)
    truth: dict[str, list[Row]] = field(default_factory=dict)


def days(start: date, end: date) -> Iterator[date]:
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, round(rng.gauss(lam, math.sqrt(lam))))
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def weighted(rng: random.Random, pairs: list[tuple[str, float]]) -> str:
    return rng.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


def company_variants(name: str) -> list[str]:
    """Ways the same company gets typed into different tools."""
    words = name.split()
    typo = words[-1]
    if len(typo) > 4:
        typo = typo[:2] + typo[3] + typo[2] + typo[4:]
    return [
        f"{name} Inc.",
        f"{name}, Inc",
        name.upper(),
        name.replace(" ", "").lower(),
        " ".join([*words[:-1], typo]),
        f"{name} Ltd",
    ]


class _Builder:
    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.w = World(seed=seed)
        for name in [
            "campaigns",
            "ad_spend_daily",
            "web_sessions_daily",
            "leads",
            "apollo_accounts",
            "apollo_contacts",
            "apollo_sequences",
            "apollo_sequence_enrollments",
            "webinar_registrations",
            "pipedrive_organizations",
            "pipedrive_persons",
            "pipedrive_deals",
        ]:
            self.w.tables[name] = []
        for name in [
            "golden_accounts",
            "golden_people",
            "entity_crosswalk",
            "lead_attribution_truth",
        ]:
            self.w.truth[name] = []
        self.companies: list[Row] = []
        self.company_apollo: dict[str, list[str]] = {}
        self.contacts: dict[str, Row] = {}  # apollo contact id -> row
        self.contact_person: dict[str, str] = {}  # apollo contact id -> canonical person
        self.company_pd_orgs: dict[str, list[str]] = {}
        self.person_pd: dict[str, str] = {}  # canonical person -> pipedrive person id

    def rng(self, part: str) -> random.Random:
        return random.Random(f"{self.seed}:{part}")

    # ---------- reference data ----------
    def build_companies(self) -> None:
        rng = self.rng("companies")
        pairs = [(p, s) for p in PREFIXES for s in SUFFIXES]
        chosen = rng.sample(pairs, 260)
        for i, (prefix, suffix) in enumerate(chosen, start=1):
            name = f"{prefix} {suffix}"
            company = {
                "canonical_account_id": f"acct_{i:04d}",
                "canonical_name": name,
                "domain": f"{prefix}{suffix}".lower() + ".example",
                "industry": SUFFIXES[suffix],
                "employee_count": rng.choice(EMPLOYEE_BANDS),
                "country": weighted(rng, COUNTRIES),
            }
            self.companies.append(company)
            self.w.truth["golden_accounts"].append(dict(company))

        apollo = self.w.tables["apollo_accounts"]
        for c in self.companies:
            ids = []
            copies = 2 if rng.random() < 0.08 else 1
            for n in range(copies):
                aid = f"apa_{len(apollo) + 1:04d}"
                name = (
                    c["canonical_name"]
                    if n == 0
                    else rng.choice(company_variants(c["canonical_name"]))
                )
                domain = c["domain"] if n == 0 or rng.random() < 0.5 else "www." + c["domain"]
                apollo.append(
                    {
                        "account_id": aid,
                        "name": name,
                        "domain": domain,
                        "industry": c["industry"],
                        "employee_count": c["employee_count"],
                        "country": c["country"],
                    }
                )
                self.crosswalk("account", "apollo", aid, c["canonical_account_id"])
                ids.append(aid)
            self.company_apollo[c["canonical_account_id"]] = ids

        self.w.tables["campaigns"] = [
            {
                "campaign_id": c.campaign_id,
                "name": c.name,
                "channel": c.channel,
                "kind": c.kind,
                "start_date": c.start,
                "end_date": c.end,
                "status": self.campaign_status(c),
                "owner": cat.person(c.owner),
                "objective": c.objective,
                "audience": c.audience,
                "target_cpl_usd": c.target_cpl,
                "daily_budget_usd": round(c.daily_budget, 2),
            }
            for c in cat.CAMPAIGNS
        ]
        self.w.tables["apollo_sequences"] = [
            {
                "sequence_id": s.sequence_id,
                "name": s.name,
                "steps": s.steps,
                "start_date": s.start,
                "end_date": s.end,
                "owner": cat.person(s.owner),
            }
            for s in cat.SEQUENCES
        ]

    @staticmethod
    def campaign_status(c: cat.Campaign) -> str:
        if c.campaign_id == "C02":
            return "paused"
        if c.campaign_id == "C05":
            return "stopped_early"
        return "active" if c.end >= cat.END else "ended"

    def crosswalk(self, entity: str, system: str, source_id: str, canonical: str) -> None:
        self.w.truth["entity_crosswalk"].append(
            {
                "entity_type": entity,
                "source_system": system,
                "source_id": source_id,
                "canonical_id": canonical,
            }
        )

    def new_contact(self, rng: random.Random, created: date, source: str) -> str:
        company = rng.choice(self.companies)
        canonical = f"per_{len(self.w.truth['golden_people']) + 1:05d}"
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        email_local = f"{first}.{last}".lower().replace("'", "")
        email = f"{email_local}@{company['domain']}"
        title = rng.choice(TITLES)
        self.w.truth["golden_people"].append(
            {
                "canonical_person_id": canonical,
                "first_name": first,
                "last_name": last,
                "email": email,
                "title": title,
                "canonical_account_id": company["canonical_account_id"],
            }
        )
        cid = f"apc_{len(self.w.tables['apollo_contacts']) + 1:05d}"
        row = {
            "contact_id": cid,
            "account_id": rng.choice(self.company_apollo[company["canonical_account_id"]]),
            "first_name": first,
            "last_name": last,
            "title": title,
            "email": email,
            "created_date": created,
            "source": source,
        }
        self.w.tables["apollo_contacts"].append(row)
        self.contacts[cid] = row
        self.contact_person[cid] = canonical
        self.crosswalk("person", "apollo", cid, canonical)
        return cid

    # ---------- marketing activity ----------
    def add_lead(
        self,
        rng: random.Random,
        day: date,
        campaign_id: str | None,
        channel: str,
        contact_id: str | None = None,
    ) -> None:
        leads = self.w.tables["leads"]
        lead_id = f"lead_{len(leads) + 1:05d}"
        if contact_id is None:
            contact_id = self.new_contact(rng, day, "inbound_lead")
        utm_source, utm_medium = {
            "linkedin": ("linkedin", "paid_social"),
            "google_search": ("google", "cpc"),
            "meta": ("facebook", "paid_social"),
            "partner": ("brightlane", "partner"),
            "email": ("newsletter", "email"),
            "webinar": ("webinar", "event"),
        }.get(channel, ("", ""))
        recorded_campaign, recorded_channel = campaign_id, channel
        if channel == "google_search" and cat.UTM_BUG_START <= day <= cat.UTM_BUG_END:
            self.w.truth["lead_attribution_truth"].append(
                {
                    "lead_id": lead_id,
                    "true_campaign_id": campaign_id,
                    "true_channel": channel,
                    "recorded_channel": "direct",
                }
            )
            recorded_campaign, recorded_channel, utm_source, utm_medium = None, "direct", "", ""
        leads.append(
            {
                "lead_id": lead_id,
                "created_date": day,
                "contact_id": contact_id,
                "campaign_id": recorded_campaign,
                "channel": recorded_channel,
                "utm_source": utm_source,
                "utm_medium": utm_medium,
                "utm_campaign": (recorded_campaign or "").lower(),
                "status": "new",
                # Not public: the true source, used to decide downstream conversion.
                "_true_source": campaign_id or channel,
            }
        )

    def build_paid_and_inbound(self) -> None:
        rng = self.rng("activity")
        spend_rows = self.w.tables["ad_spend_daily"]
        sessions = self.w.tables["web_sessions_daily"]
        for day in days(cat.START, cat.END):
            clicks_by_channel: dict[str, int] = {}
            for c in cat.CAMPAIGNS:
                if not (c.start <= day <= c.end) or c.daily_budget == 0:
                    continue
                budget = c.daily_budget
                if c.campaign_id == "C01" and day >= cat.RETARGETING_PAUSE:
                    budget += cat.REALLOCATED_BUDGET
                if c.kind == "partner":
                    spend = round(budget, 2)
                    clicks = poisson(rng, 9)
                    impressions = 0
                    lam = 1.35
                else:
                    spend = round(budget * rng.uniform(0.92, 1.0), 2)
                    clicks = round(spend / c.cpc * rng.uniform(0.9, 1.1))
                    impressions = round(clicks / c.ctr * rng.uniform(0.9, 1.1))
                    lam = clicks * c.cvr
                spend_rows.append(
                    {
                        "date": day,
                        "campaign_id": c.campaign_id,
                        "channel": c.spend_channel,
                        "spend_usd": spend,
                        "impressions": impressions,
                        "clicks": clicks,
                    }
                )
                ch = c.spend_channel
                clicks_by_channel[ch] = clicks_by_channel.get(ch, 0) + clicks
                if c.kind != "event":
                    for _ in range(poisson(rng, lam)):
                        self.add_lead(rng, day, c.campaign_id, c.channel)

            newsletter_day = day.weekday() == 1 and day.day <= 7  # first Tuesday
            for _ in range(poisson(rng, 1.4)):
                self.add_lead(rng, day, None, "organic")
            for _ in range(poisson(rng, 0.9)):
                self.add_lead(rng, day, None, "direct")
            for _ in range(poisson(rng, 6.0 if newsletter_day else 0.4)):
                self.add_lead(rng, day, "C08", "email")

            baseline = {
                "organic": rng.gauss(260, 25),
                "direct": rng.gauss(120, 15),
                "email": rng.gauss(900 if newsletter_day else 40, 10),
            }
            for ch in ["linkedin", "google_search", "meta", "partner"]:
                if clicks_by_channel.get(ch):
                    baseline[ch] = clicks_by_channel[ch] * rng.uniform(0.82, 0.92)
            for ch, n in sorted(baseline.items()):
                sessions.append({"date": day, "channel": ch, "sessions": max(0, round(n))})

    def build_webinars(self) -> None:
        rng = self.rng("webinars")
        regs = self.w.tables["webinar_registrations"]
        mix = {
            "C06": (
                [("email", 0.52), ("linkedin", 0.23), ("organic_social", 0.17), ("partner", 0.08)],
                430,
                0.41,
            ),
            "C07": ([("email", 0.60), ("linkedin", 0.25), ("organic_social", 0.15)], 215, 0.28),
        }
        for cid, (sources, mean, attend) in mix.items():
            c = cat.CAMPAIGN_BY_ID[cid]
            total = round(rng.gauss(mean, mean * 0.04))
            window = list(days(c.start, c.end))
            weights = [1 + 3 * (i / len(window)) ** 2 for i in range(len(window))]
            existing = [k for k, v in self.contacts.items() if v["created_date"] < c.start]
            for day in sorted(rng.choices(window, weights=weights, k=total)):
                if existing and rng.random() < 0.45:
                    contact_id = rng.choice(existing)
                else:
                    contact_id = self.new_contact(rng, day, "webinar")
                    self.add_lead(rng, day, cid, "webinar", contact_id)
                regs.append(
                    {
                        "registration_id": f"reg_{len(regs) + 1:05d}",
                        "campaign_id": cid,
                        "contact_id": contact_id,
                        "registered_date": day,
                        "source": weighted(rng, sources),
                        "attended": rng.random() < attend,
                    }
                )

    def build_outreach(self) -> list[tuple[date, str, str]]:
        """Returns meetings booked: (date, apollo contact id, sequence id)."""
        rng = self.rng("outreach")
        enrol = self.w.tables["apollo_sequence_enrollments"]
        meetings: list[tuple[date, str, str]] = []

        def enroll(seq: cat.Sequence, day: date, contact_id: str) -> None:
            replied = rng.random() < seq.reply_rate
            reply_date = day + timedelta(days=rng.randint(2, 20)) if replied else None
            if reply_date and reply_date > cat.END:
                replied, reply_date = False, None
            booked = replied and rng.random() < 0.42
            meeting_date = (
                reply_date + timedelta(days=rng.randint(2, 7)) if (booked and reply_date) else None
            )
            if meeting_date and meeting_date > cat.END:
                booked, meeting_date = False, None
            steps = seq.steps if not replied else rng.randint(1, seq.steps)
            enrol.append(
                {
                    "enrollment_id": f"enr_{len(enrol) + 1:05d}",
                    "sequence_id": seq.sequence_id,
                    "contact_id": contact_id,
                    "enrolled_date": day,
                    "steps_sent": steps,
                    "opened": replied or rng.random() < 0.52,
                    "replied": replied,
                    "reply_date": reply_date,
                    "meeting_booked": booked,
                    "meeting_date": meeting_date,
                }
            )
            if booked and meeting_date:
                meetings.append((meeting_date, contact_id, seq.sequence_id))

        s01, s02, s03 = (cat.SEQUENCE_BY_ID[s] for s in ("S01", "S02", "S03"))
        for day in days(cat.START, cat.END):
            if day.weekday() >= 5:
                continue
            ab = day >= s02.start
            for _ in range(poisson(rng, 3.0 if ab else 6.0)):
                enroll(s01, day, self.new_contact(rng, day, "prospecting"))
            if ab:
                for _ in range(poisson(rng, 3.0)):
                    enroll(s02, day, self.new_contact(rng, day, "prospecting"))
        attendees = [
            r
            for r in self.w.tables["webinar_registrations"]
            if r["campaign_id"] == "C06" and r["attended"]
        ]
        for r in attendees:
            enroll(s03, s03.start + timedelta(days=rng.randint(0, 1)), r["contact_id"])
        return meetings

    # ---------- CRM ----------
    def pd_org(self, rng: random.Random, canonical_account: str) -> str:
        orgs = self.w.tables["pipedrive_organizations"]
        existing = self.company_pd_orgs.setdefault(canonical_account, [])
        if existing and rng.random() > 0.1:
            return existing[0]
        company = next(c for c in self.companies if c["canonical_account_id"] == canonical_account)
        name = company["canonical_name"]
        if existing or rng.random() < 0.4:
            name = rng.choice(company_variants(name))
        oid = f"pdo_{len(orgs) + 1:04d}"
        orgs.append(
            {
                "org_id": oid,
                "name": name,
                "website": rng.choice([company["domain"], "https://" + company["domain"], ""]),
                "country": company["country"],
            }
        )
        existing.append(oid)
        self.crosswalk("account", "pipedrive", oid, canonical_account)
        return oid

    def pd_person(self, rng: random.Random, contact_id: str, org_id: str) -> str:
        canonical = self.contact_person[contact_id]
        if canonical in self.person_pd and rng.random() < 0.85:
            return self.person_pd[canonical]
        c = self.contacts[contact_id]
        first = c["first_name"]
        if first in NICKNAMES and rng.random() < 0.3:
            first = NICKNAMES[first]
        email = c["email"]
        roll = rng.random()
        if roll < 0.1:
            email = email.split("@")[0] + "@mail.example"
        elif roll < 0.15:
            email = email.upper()
        persons = self.w.tables["pipedrive_persons"]
        pid = f"pdp_{len(persons) + 1:05d}"
        persons.append(
            {
                "person_id": pid,
                "org_id": org_id,
                "name": f"{first} {c['last_name']}",
                "email": email,
                "job_title": c["title"],
            }
        )
        self.person_pd.setdefault(canonical, pid)
        self.crosswalk("person", "pipedrive", pid, canonical)
        return pid

    def build_crm(self, meetings: list[tuple[date, str, str]]) -> None:
        rng = self.rng("crm")
        deals = self.w.tables["pipedrive_deals"]
        sources: list[tuple[date, str, str, str | None, str | None]] = []
        for lead in self.w.tables["leads"]:
            true_source = lead["_true_source"]
            r = rng.random()
            if r < 0.22:
                lead["status"] = "disqualified"
            elif r < 0.22 + SQL_RATE.get(true_source, 0.2):
                lead["status"] = "sql"
                created = lead["created_date"] + timedelta(days=rng.randint(5, 25))
                if created <= cat.END:
                    sources.append(
                        (created, lead["contact_id"], lead["channel"], lead["campaign_id"], None)
                    )
                    lead["_win_key"] = true_source
            elif rng.random() < 0.55:
                lead["status"] = "mql"
        for meeting_date, meeting_contact, meeting_seq in meetings:
            if rng.random() < 0.55:
                created = meeting_date + timedelta(days=3)
                if created <= cat.END:
                    sources.append((created, meeting_contact, "outbound", None, meeting_seq))
        sources.sort(key=lambda s: (s[0], s[1]))

        for created, contact_id, channel, campaign_id, seq_id in sources:
            canonical_person = self.contact_person[contact_id]
            person_row = next(
                p
                for p in self.w.truth["golden_people"]
                if p["canonical_person_id"] == canonical_person
            )
            org_id = self.pd_org(rng, person_row["canonical_account_id"])
            person_id = self.pd_person(rng, contact_id, org_id)
            win_key = campaign_id if campaign_id else ("outbound" if seq_id else channel)
            win_rate = WIN_RATE.get(win_key, 0.22)
            cycle = rng.randint(25, 90)
            close = created + timedelta(days=cycle)
            status, stage, close_date, lost_reason = "open", "", None, ""
            if close <= cat.END:
                close_date = close
                if rng.random() < win_rate:
                    status, stage = "won", "Won"
                else:
                    status, stage, lost_reason = "lost", "Lost", rng.choice(LOST_REASONS)
            else:
                progress = (cat.END - created).days / cycle
                stage = cat.DEAL_STAGES[min(3, int(progress * 4))]
            org_name = next(
                o["name"] for o in self.w.tables["pipedrive_organizations"] if o["org_id"] == org_id
            )
            deals.append(
                {
                    "deal_id": f"pdd_{len(deals) + 1:04d}",
                    "title": f"{org_name} - {cat.PRODUCT}",
                    "org_id": org_id,
                    "person_id": person_id,
                    "value_usd": round(rng.uniform(12000, 60000) / 500) * 500,
                    "stage": stage,
                    "status": status,
                    "created_date": created,
                    "close_date": close_date,
                    "lost_reason": lost_reason,
                    "owner": rng.choice(ACCOUNT_EXECS),
                    "source_channel": channel,
                    "source_campaign_id": campaign_id,
                    "source_sequence_id": seq_id,
                }
            )
        for lead in self.w.tables["leads"]:
            lead.pop("_true_source", None)
            lead.pop("_win_key", None)


def generate(seed: int = 42) -> World:
    """Build the whole world. Same seed, same output."""
    b = _Builder(seed)
    b.build_companies()
    b.build_paid_and_inbound()
    b.build_webinars()
    meetings = b.build_outreach()
    b.build_crm(meetings)
    b.w.tables["leads"].sort(key=lambda r: r["lead_id"])
    return b.w
