"""Metric definitions shared by the documents, the eval set and the tests.

These follow the metrics glossary playbook (doc ``pb_metrics_glossary``), so a
number quoted in a doc, a reference answer and a SQL query all mean the same thing.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from mops_copilot.synth import catalog as cat
from mops_copilot.synth.world import Row, World


def month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    end = date(year + (month == 12), month % 12 + 1, 1)
    return start, date.fromordinal(end.toordinal() - 1)


def spend(
    w: World, start: date, end: date, campaigns: list[str] | None = None, channel: str | None = None
) -> float:
    return round(
        sum(
            r["spend_usd"]
            for r in w.tables["ad_spend_daily"]
            if start <= r["date"] <= end
            and (campaigns is None or r["campaign_id"] in campaigns)
            and (channel is None or r["channel"] == channel)
        ),
        2,
    )


def leads(
    w: World, start: date, end: date, campaigns: list[str] | None = None, channel: str | None = None
) -> list[Row]:
    return [
        r
        for r in w.tables["leads"]
        if start <= r["created_date"] <= end
        and (campaigns is None or r["campaign_id"] in campaigns)
        and (channel is None or r["channel"] == channel)
    ]


@dataclass(frozen=True)
class Cpl:
    spend: float
    leads: int

    @property
    def cpl(self) -> float:
        return round(self.spend / self.leads, 2) if self.leads else float("nan")


def paid_cpl(w: World, start: date, end: date, campaigns: list[str] | None = None) -> Cpl:
    """Paid CPL: paid media spend / leads attributed to those campaigns.

    Event campaigns (webinars) are excluded; they report cost per registration.
    """
    ids = campaigns or cat.PAID_MEDIA
    return Cpl(spend(w, start, end, ids), len(leads(w, start, end, ids)))


def monthly_paid_cpl(
    w: World, month: int, campaigns: list[str] | None = None, until: date | None = None
) -> Cpl:
    start, end = month_bounds(2026, month)
    return paid_cpl(w, start, min(end, until) if until else end, campaigns)


def utm_bug_misattributed(w: World) -> int:
    return len(w.truth["lead_attribution_truth"])


@dataclass(frozen=True)
class WebinarStats:
    registrations: int
    attended: int
    by_source: dict[str, int]
    promo_spend: float
    new_contacts: int

    @property
    def attendance_rate(self) -> float:
        return round(100 * self.attended / self.registrations, 1)

    @property
    def cost_per_registration(self) -> float:
        return round(self.promo_spend / self.registrations, 2)


def webinar_stats(w: World, campaign_id: str) -> WebinarStats:
    regs = [r for r in w.tables["webinar_registrations"] if r["campaign_id"] == campaign_id]
    by_source: dict[str, int] = defaultdict(int)
    for r in regs:
        by_source[r["source"]] += 1
    c = cat.CAMPAIGN_BY_ID[campaign_id]
    return WebinarStats(
        registrations=len(regs),
        attended=sum(r["attended"] for r in regs),
        by_source=dict(sorted(by_source.items(), key=lambda kv: -kv[1])),
        promo_spend=spend(w, c.start, c.end, [campaign_id]),
        new_contacts=len([r for r in w.tables["leads"] if r["campaign_id"] == campaign_id]),
    )


@dataclass(frozen=True)
class SequenceStats:
    enrolled: int
    replied: int
    meetings: int

    @property
    def reply_rate(self) -> float:
        return round(100 * self.replied / self.enrolled, 1) if self.enrolled else 0.0

    @property
    def meeting_rate(self) -> float:
        return round(100 * self.meetings / self.enrolled, 1) if self.enrolled else 0.0


def sequence_stats(
    w: World, sequence_id: str, enrolled_from: date | None = None, as_of: date = cat.END
) -> SequenceStats:
    rows = [
        r
        for r in w.tables["apollo_sequence_enrollments"]
        if r["sequence_id"] == sequence_id
        and r["enrolled_date"] <= as_of
        and (enrolled_from is None or r["enrolled_date"] >= enrolled_from)
    ]
    return SequenceStats(
        enrolled=len(rows),
        replied=sum(1 for r in rows if r["replied"] and r["reply_date"] <= as_of),
        meetings=sum(1 for r in rows if r["meeting_booked"] and r["meeting_date"] <= as_of),
    )


@dataclass(frozen=True)
class WinRate:
    won: int
    lost: int
    won_value: float

    @property
    def rate(self) -> float:
        closed = self.won + self.lost
        return round(100 * self.won / closed, 1) if closed else 0.0


def win_rate(
    w: World,
    source_channel: str | None = None,
    campaign_id: str | None = None,
    closed_from: date | None = None,
    closed_to: date | None = None,
) -> WinRate:
    rows = [
        d
        for d in w.tables["pipedrive_deals"]
        if d["status"] in ("won", "lost")
        and (source_channel is None or d["source_channel"] == source_channel)
        and (campaign_id is None or d["source_campaign_id"] == campaign_id)
        and (closed_from is None or d["close_date"] >= closed_from)
        and (closed_to is None or d["close_date"] <= closed_to)
    ]
    won = [d for d in rows if d["status"] == "won"]
    return WinRate(len(won), len(rows) - len(won), float(sum(d["value_usd"] for d in won)))


def money(x: float) -> str:
    return f"${x:,.0f}"


def money2(x: float) -> str:
    return f"${x:,.2f}"


def pct_change(a: float, b: float) -> float:
    return round(100 * (b - a) / a, 1)
