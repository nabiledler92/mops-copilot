"""Eval set v0: questions with reference answers, source IDs and the exact facts the
answer depends on, all computed from the generated world.

Each item:
    id, slice (docs | data | mixed), kind, question, reference_answer,
    source_ids (doc IDs, or "table:<name>" for tables), facts (numbers to check).

``kind`` says what a docs question tests:
    direct       worded much like the doc that answers it
    paraphrase   worded differently from the doc, so keyword overlap is low
    multi_doc    needs facts from two docs
    unanswerable no doc answers it; the reference answer is IDK
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from typing import Any

from mops_copilot.synth import catalog as cat
from mops_copilot.synth import metrics as m
from mops_copilot.synth.world import World

Item = dict[str, Any]
T = "table:"
# Must match the copilot's abstain answer (mops_copilot.rag.graph.IDK).
IDK = "I don't know based on the available documents."


def _item(
    iid: str,
    slc: str,
    question: str,
    answer: str,
    sources: list[str],
    facts: dict[str, Any] | None = None,
    kind: str = "direct",
) -> Item:
    return {
        "id": iid,
        "slice": slc,
        "kind": kind,
        "question": question,
        "reference_answer": answer,
        "source_ids": sources,
        "facts": facts or {},
    }


def docs_slice(w: World) -> list[Item]:
    meta = m.paid_cpl(w, date(2026, 5, 6), date(2026, 6, 16), ["C05"])
    return [
        _item(
            "d01",
            "docs",
            "What target cost per lead was set for LinkedIn Prospecting?",
            "The brief sets a target CPL of $220 for LinkedIn Prospecting - Ops Leaders (C01).",
            ["brief_c01"],
            {"target_cpl_usd": 220},
        ),
        _item(
            "d02",
            "docs",
            "How do we define a marketing-qualified lead?",
            "An MQL fits the target profile (RevOps, Marketing Ops or Sales Ops role at a "
            "200-5,000 employee company) and has shown interest, such as a demo request, a "
            "webinar attendance or two content downloads in 30 days.",
            ["pb_lead_lifecycle"],
        ),
        _item(
            "d03",
            "docs",
            "Why was the Meta lookalike test stopped early?",
            f"CPL stayed well above the $225 stop rule after four weeks "
            f"({m.money(meta.cpl)} against a $150 target) and leads were mostly students "
            f"and consultants, so it was stopped on 16 June instead of 30 June and the "
            f"budget moved back to LinkedIn.",
            ["pm_meta_test", "brief_c05"],
            {"cpl_usd": meta.cpl, "target_cpl_usd": 150},
        ),
        _item(
            "d04",
            "docs",
            "What caused the July tracking incident and how was it fixed?",
            "A tag manager change published on 7 July rewrote the demo form redirect and "
            "dropped the query string, so Google Search leads from 8 to 21 July lost their "
            "UTMs and were recorded as direct. The redirect rule was rolled back on 22 July "
            "and a daily alert was added for paid leads arriving without UTMs.",
            ["pm_utm_incident"],
            {},  # the question asks for cause and fix, not the lead count
        ),
        _item(
            "d05",
            "docs",
            "What did the team decide about LinkedIn Retargeting on 6 October, and why?",
            "They paused LinkedIn Retargeting (C02) because the refreshed creative was "
            "rejected in LinkedIn's ad review on 5 October and the old creative was past the "
            "frequency limit. Its $400/day moved into LinkedIn Prospecting, which went to "
            "$1,000/day, with the risk that blended CPL would rise.",
            ["mtg_2026_10_06"],
        ),
        _item(
            "d06",
            "docs",
            "What did we change in the webinar playbook after the June webinar?",
            "Pick a practical topic, book an outside (ideally customer) speaker six weeks "
            "ahead, start promotion four weeks out, send three reminder emails, enrol "
            "attendees in a follow-up sequence within a day and write a post-mortem within "
            "three weeks.",
            ["pb_webinar", "pm_webinar_jun"],
        ),
        _item(
            "d07",
            "docs",
            "Are webinar campaigns included in cost per lead?",
            "No. CPL covers paid media campaigns only (C01, C02, C03, C04, C05, C09). "
            "Webinars are reported by cost per registration instead, even though they have "
            "LinkedIn promotion spend.",
            ["pb_metrics_glossary"],
        ),
        _item(
            "d08",
            "docs",
            "What was the registration goal for the Fixing Pipeline Attribution webinar?",
            "350 registrations, for the live session on 17 September 2026.",
            ["brief_c06"],
            {"registration_goal": 350},
        ),
        _item(
            "d09",
            "docs",
            "Who owns the Brightlane partner campaign and what did it cost?",
            "Chloe Bennett owns it. It was a fixed $12,000 sponsorship fee to Brightlane, "
            "booked evenly across July and August.",
            ["brief_c09"],
            {"fee_usd": 12000},
        ),
        _item(
            "d10",
            "docs",
            "What was the stop rule for the Meta test?",
            "If CPL was above $225 after four weeks, stop the test early and move the "
            "budget back to LinkedIn.",
            ["brief_c05"],
            {"stop_cpl_usd": 225},
        ),
        _item(
            "d11",
            "docs",
            "How is win rate defined?",
            "Deals won divided by deals closed (won plus lost) in the period, by close date; "
            "open deals are not counted.",
            ["pb_metrics_glossary"],
        ),
        _item(
            "d12",
            "docs",
            "What outbound A/B test is the SDR team running, and how is it judged?",
            "From 1 July new prospects are split evenly between S01 (7 steps) and S02 "
            "(4 steps, shorter). Reply rate is the success metric and meeting rate the "
            "secondary metric, with a review after eight weeks.",
            ["pb_outreach"],
        ),
        _item(
            "d13",
            "docs",
            "How quickly must SDRs follow up on an MQL?",
            "Within one business day.",
            ["pb_lead_lifecycle"],
        ),
        _item(
            "d14",
            "docs",
            "Did we backfill the leads hit by the July tracking bug?",
            "No. The team decided not to backfill CRM records because leads could not be "
            "matched to clicks with certainty; reports covering July should note the "
            "incident instead.",
            ["pm_utm_incident"],
        ),
    ]


def hard_docs_slice(w: World) -> list[Item]:
    """Harder docs questions, so retrieval and prompt changes can show a difference."""
    jun, sep = m.webinar_stats(w, "C07"), m.webinar_stats(w, "C06")
    partner = m.paid_cpl(w, date(2026, 7, 1), date(2026, 8, 31), ["C09"])
    s01 = m.sequence_stats(w, "S01", date(2026, 7, 1), date(2026, 8, 30))
    s02 = m.sequence_stats(w, "S02", date(2026, 7, 1), date(2026, 8, 30))
    sep_cpl = m.monthly_paid_cpl(w, 9)
    oct_cpl = m.monthly_paid_cpl(w, 10, until=date(2026, 10, 26))
    p, md, no = "paraphrase", "multi_doc", "unanswerable"
    return [
        # Worded away from the doc's own terms.
        _item(
            "d15",
            "docs",
            "What's the most we want to pay for a lead from ads shown when people search "
            "for our company by name?",
            "The Google Search - Brand brief (C03) sets a target cost per lead of $40.",
            ["brief_c03"],
            {"target_cpl_usd": 40},
            kind=p,
        ),
        _item(
            "d16",
            "docs",
            "Who looks after the cold email cadences the SDRs send?",
            "Arjun Mehta owns the outbound sequence playbook; sequences run in Apollo.",
            ["pb_outreach"],
            {"owner": "Arjun Mehta"},
            kind=p,
        ),
        _item(
            "d17",
            "docs",
            "A university student filled in our demo form. What status should that lead get?",
            "Disqualified: students, competitors, consultants and companies outside the "
            "profile are disqualified.",
            ["pb_lead_lifecycle"],
            {"status": "disqualified"},
            kind=p,
        ),
        _item(
            "d18",
            "docs",
            "When do we swap out the ads we show to people who already visited the site?",
            "The LinkedIn Retargeting creative is refreshed when frequency passes 8 per "
            "member per month.",
            ["brief_c02"],
            {"frequency_limit": 8},
            kind=p,
        ),
        _item(
            "d19",
            "docs",
            "How do we work out the return we get on ad dollars?",
            "ROAS is the value of won deals whose source campaign is a paid campaign, "
            "divided by that campaign's spend over the same period.",
            ["pb_metrics_glossary"],
            kind=p,
        ),
        _item(
            "d20",
            "docs",
            "Why did so few people show up live to the beginner data session?",
            f"Only one reminder email was sent, the day before, so attendance at Marketing "
            f"Data 101 was {jun.attendance_rate}%. The beginner topic also drew a broad "
            f"audience with few ops leaders.",
            ["pm_webinar_jun"],
            {"attendance_pct": jun.attendance_rate},
            kind=p,
        ),
        # Need facts from two docs.
        _item(
            "d21",
            "docs",
            "Did the June and September webinars hit their registration goals?",
            f"June's Marketing Data 101 missed: {jun.registrations} registrations against a "
            f"goal of 300. September's Fixing Pipeline Attribution beat it: "
            f"{sep.registrations} against a goal of 350.",
            ["pm_webinar_jun", "pm_webinar_sep"],
            {"jun_registrations": jun.registrations, "sep_registrations": sep.registrations},
            kind=md,
        ),
        _item(
            "d22",
            "docs",
            "Did the Brightlane partnership beat its target cost per lead?",
            f"Yes. The target CPL was $175 and it delivered {partner.leads} leads for "
            f"$12,000, a CPL of {m.money(partner.cpl)}.",
            ["brief_c09", "mtg_2026_08_31"],
            {"target_cpl_usd": 175, "cpl_usd": partner.cpl},
            kind=md,
        ),
        _item(
            "d23",
            "docs",
            "Which outbound sequence is winning the A/B test on its success metric?",
            f"S02, the short 4-step sequence. Reply rate is the success metric, and at the "
            f"eight-week review S02 had {s02.reply_rate}% against {s01.reply_rate}% for S01.",
            ["pb_outreach", "mtg_2026_08_31"],
            {"s02_reply_pct": s02.reply_rate, "s01_reply_pct": s01.reply_rate},
            kind=md,
        ),
        _item(
            "d24",
            "docs",
            "How did cost per registration for the September webinar compare with June's?",
            f"It fell from {m.money2(jun.cost_per_registration)} in June to "
            f"{m.money2(sep.cost_per_registration)} in September.",
            ["pm_webinar_jun", "pm_webinar_sep"],
            {
                "jun_cost_per_registration": jun.cost_per_registration,
                "sep_cost_per_registration": sep.cost_per_registration,
            },
            kind=md,
        ),
        _item(
            "d25",
            "docs",
            "What daily budget did LinkedIn Prospecting start with, and what did it go to "
            "in October?",
            "It started at $600/day and went to $1,000/day on 6 October, when the "
            "Retargeting budget moved into it.",
            ["brief_c01", "mtg_2026_10_06"],
            {"start_daily_usd": 600, "october_daily_usd": 1000},
            kind=md,
        ),
        _item(
            "d26",
            "docs",
            "Why was LinkedIn Retargeting paused, and what happened to blended CPL after?",
            f"The refreshed creative was rejected in LinkedIn's ad review and the old "
            f"creative was past the frequency limit, so it was paused on 6 October. Blended "
            f"paid CPL rose from {m.money(sep_cpl.cpl)} in September to "
            f"{m.money(oct_cpl.cpl)} for 1-26 October.",
            ["mtg_2026_10_06", "mtg_2026_10_27"],
            {"sep_cpl_usd": sep_cpl.cpl, "oct_cpl_usd": oct_cpl.cpl},
            kind=md,
        ),
        # No doc answers these: the copilot should say it doesn't know.
        _item(
            "d27",
            "docs",
            "What budget did we set for trade shows in 2027?",
            IDK,
            [],
            kind=no,
        ),
        _item(
            "d28", "docs", "What was the cost per lead of our TikTok campaign?", IDK, [], kind=no
        ),
        _item(
            "d29",
            "docs",
            "Which agency designed the co-branded guide with Brightlane, and what did it charge?",
            IDK,
            [],
            kind=no,
        ),
        _item(
            "d30",
            "docs",
            "What is our customer churn rate?",
            IDK,
            [],
            kind=no,
        ),
    ]


def data_slice(w: World) -> list[Item]:
    items: list[Item] = []
    sep = m.monthly_paid_cpl(w, 9)
    items.append(
        _item(
            "a01",
            "data",
            "How much did we spend on paid media in September 2026?",
            f"{m.money(sep.spend)} across the paid media campaigns.",
            [T + "ad_spend_daily", T + "campaigns"],
            {"spend_usd": sep.spend},
        )
    )

    aug_c01 = len(m.leads(w, date(2026, 8, 1), date(2026, 8, 31), ["C01"]))
    items.append(
        _item(
            "a02",
            "data",
            "How many leads did LinkedIn Prospecting generate in August 2026?",
            f"{aug_c01} leads.",
            [T + "leads"],
            {"leads": aug_c01},
        )
    )

    aug = m.monthly_paid_cpl(w, 8)
    items.append(
        _item(
            "a03",
            "data",
            "What was blended paid CPL in August 2026?",
            f"{m.money(aug.cpl)} ({m.money(aug.spend)} spend over {aug.leads} paid leads).",
            [T + "ad_spend_daily", T + "leads"],
            {"cpl_usd": aug.cpl, "spend_usd": aug.spend, "leads": aug.leads},
        )
    )

    june = Counter(r["channel"] for r in m.leads(w, date(2026, 6, 1), date(2026, 6, 30)))
    top, n = june.most_common(1)[0]
    items.append(
        _item(
            "a04",
            "data",
            "Which channel produced the most leads in June 2026?",
            f"{top}, with {n} leads.",
            [T + "leads"],
            {"channel": top, "leads": n},
        )
    )

    jun = m.webinar_stats(w, "C07")
    items.append(
        _item(
            "a05",
            "data",
            "How many people registered for the Marketing Data 101 webinar, and "
            "what share attended?",
            f"{jun.registrations} registrations, {jun.attended} attended ({jun.attendance_rate}%).",
            [T + "webinar_registrations"],
            {"registrations": jun.registrations, "attendance_rate_pct": jun.attendance_rate},
        )
    )

    s01 = m.sequence_stats(w, "S01", date(2026, 7, 1))
    s02 = m.sequence_stats(w, "S02", date(2026, 7, 1))
    items.append(
        _item(
            "a06",
            "data",
            "Compare the reply rates of sequences S01 and S02 for contacts enrolled "
            "from 1 July 2026.",
            f"S02 (short): {s02.reply_rate}% ({s02.replied} of {s02.enrolled}). S01 (7 steps): "
            f"{s01.reply_rate}% ({s01.replied} of {s01.enrolled}).",
            [T + "apollo_sequence_enrollments", T + "apollo_sequences"],
            {"s01_reply_rate_pct": s01.reply_rate, "s02_reply_rate_pct": s02.reply_rate},
        )
    )

    web = m.win_rate(w, source_channel="webinar")
    allr = m.win_rate(w)
    items.append(
        _item(
            "a07",
            "data",
            "What is the win rate on closed deals sourced from webinars, compared "
            "with all closed deals?",
            f"Webinar-sourced: {web.rate}% ({web.won} won of {web.won + web.lost} closed). All "
            f"deals: {allr.rate}% ({allr.won} of {allr.won + allr.lost}).",
            [T + "pipedrive_deals"],
            {"webinar_win_rate_pct": web.rate, "all_win_rate_pct": allr.rate},
        )
    )

    q3 = m.win_rate(w, closed_from=date(2026, 7, 1), closed_to=date(2026, 9, 30))
    items.append(
        _item(
            "a08",
            "data",
            "What was the total value of deals won in Q3 2026?",
            f"{m.money(q3.won_value)} from {q3.won} won deals (closed 1 July to 30 September).",
            [T + "pipedrive_deals"],
            {"won_value_usd": q3.won_value, "won_deals": q3.won},
        )
    )

    open_deals = [x for x in w.tables["pipedrive_deals"] if x["status"] == "open"]
    pipe = float(sum(x["value_usd"] for x in open_deals))
    items.append(
        _item(
            "a09",
            "data",
            "How much open pipeline is in the CRM?",
            f"{m.money(pipe)} across {len(open_deals)} open deals.",
            [T + "pipedrive_deals"],
            {"pipeline_usd": pipe, "open_deals": len(open_deals)},
        )
    )

    g = m.spend(w, cat.START, cat.END, channel="google_search")
    items.append(
        _item(
            "a10",
            "data",
            "How much did we spend on Google Search from April to October 2026?",
            f"{m.money(g)}.",
            [T + "ad_spend_daily"],
            {"spend_usd": g},
        )
    )

    jul_direct = len(m.leads(w, date(2026, 7, 1), date(2026, 7, 31), channel="direct"))
    items.append(
        _item(
            "a11",
            "data",
            "How many leads were recorded as direct in July 2026?",
            f"{jul_direct} leads.",
            [T + "leads"],
            {"leads": jul_direct},
        )
    )

    by_owner: dict[str, float] = defaultdict(float)
    for x in w.tables["pipedrive_deals"]:
        if x["status"] == "won":
            by_owner[x["owner"]] += x["value_usd"]
    best = max(by_owner.items(), key=lambda kv: kv[1])
    items.append(
        _item(
            "a12",
            "data",
            "Which account executive has won the most deal value?",
            f"{best[0]}, with {m.money(best[1])} won.",
            [T + "pipedrive_deals"],
            {"owner": best[0], "won_value_usd": best[1]},
        )
    )

    s03 = m.sequence_stats(w, "S03")
    items.append(
        _item(
            "a13",
            "data",
            "How many meetings has the webinar follow-up sequence S03 booked?",
            f"{s03.meetings} meetings from {s03.enrolled} enrolled attendees "
            f"({s03.replied} replies).",
            [T + "apollo_sequence_enrollments"],
            {"meetings": s03.meetings},
        )
    )

    c02_q3 = m.paid_cpl(w, date(2026, 7, 1), date(2026, 9, 30), ["C02"])
    items.append(
        _item(
            "a14",
            "data",
            "What was LinkedIn Retargeting's CPL in Q3 2026?",
            f"{m.money(c02_q3.cpl)} ({c02_q3.leads} leads on {m.money(c02_q3.spend)}).",
            [T + "ad_spend_daily", T + "leads"],
            {"cpl_usd": c02_q3.cpl},
        )
    )

    li_oct = m.spend(w, date(2026, 10, 1), date(2026, 10, 31), channel="linkedin")
    items.append(
        _item(
            "a15",
            "data",
            "How much did we spend on LinkedIn in October 2026?",
            f"{m.money(li_oct)}, all on LinkedIn Prospecting and LinkedIn Retargeting (before its "
            f"pause).",
            [T + "ad_spend_daily"],
            {"spend_usd": li_oct},
        )
    )
    return items


def mixed_slice(w: World) -> list[Item]:
    items: list[Item] = []
    sep, octo = m.monthly_paid_cpl(w, 9), m.monthly_paid_cpl(w, 10)
    sep_c02 = m.monthly_paid_cpl(w, 9, ["C02"])
    oct_c01 = m.monthly_paid_cpl(w, 10, ["C01"])
    items.append(
        _item(
            "x01",
            "mixed",
            "Why did cost per lead rise in October 2026?",
            f"Blended paid CPL rose from {m.money(sep.cpl)} in September to {m.money(octo.cpl)} "
            f"in October ({m.pct_change(sep.cpl, octo.cpl):+}%). Spend was about flat "
            f"({m.money(sep.spend)} vs {m.money(octo.spend)}) but paid leads fell from "
            f"{sep.leads} to {octo.leads}. LinkedIn Retargeting, the cheapest source "
            f"({sep_c02.leads} leads at {m.money(sep_c02.cpl)} in September), was paused on "
            f"6 October after its creative failed LinkedIn's ad review, and its $400/day moved "
            f"into LinkedIn Prospecting, which bought leads at {m.money(oct_c01.cpl)} in October.",
            ["mtg_2026_10_06", "mtg_2026_10_27", T + "ad_spend_daily", T + "leads"],
            {
                "sep_cpl_usd": sep.cpl,
                "oct_cpl_usd": octo.cpl,
                "sep_leads": sep.leads,
                "oct_leads": octo.leads,
                "pause_date": "2026-10-06",
            },
        )
    )

    s6, s7 = m.webinar_stats(w, "C06"), m.webinar_stats(w, "C07")
    s03 = m.sequence_stats(w, "S03")
    items.append(
        _item(
            "x02",
            "mixed",
            "What did we learn from the last webinar campaign?",
            f"The September webinar (Fixing Pipeline Attribution) got {s6.registrations} "
            f"registrations against a goal of 350 and {s6.attendance_rate}% attendance, up from "
            f"{s7.registrations} and {s7.attendance_rate}% in June, after applying the new "
            f"playbook: practical topic, customer speaker and three reminders. Email was the top "
            f"registration source at no media cost, while LinkedIn promotion was the costly "
            f"source, so the plan is to cut LinkedIn promotion and add a newsletter send. The "
            f"follow-up sequence has booked {s03.meetings} meetings so far.",
            [
                "pm_webinar_sep",
                "pb_webinar",
                T + "webinar_registrations",
                T + "apollo_sequence_enrollments",
            ],
            {
                "registrations": s6.registrations,
                "attendance_rate_pct": s6.attendance_rate,
                "s03_meetings": s03.meetings,
            },
        )
    )

    jun_g = m.paid_cpl(w, date(2026, 6, 1), date(2026, 6, 30), ["C03", "C04"])
    jul_g = m.paid_cpl(w, date(2026, 7, 1), date(2026, 7, 31), ["C03", "C04"])
    bug = m.utm_bug_misattributed(w)
    items.append(
        _item(
            "x03",
            "mixed",
            "Why does Google Search CPL look so high in July 2026?",
            f"Reported Google CPL was {m.money(jul_g.cpl)} in July against {m.money(jun_g.cpl)} in "
            f"June because a tag manager change stripped UTMs from 8 to 21 July. About {bug} "
            f"Google leads were recorded as direct, so spend stayed but leads disappeared from "
            f"Google. Fixed 22 July, not backfilled.",
            ["pm_utm_incident", T + "ad_spend_daily", T + "leads"],
            {"jul_cpl_usd": jul_g.cpl, "jun_cpl_usd": jun_g.cpl, "misattributed_leads": bug},
        )
    )

    meta = m.paid_cpl(w, date(2026, 5, 6), date(2026, 6, 16), ["C05"])
    items.append(
        _item(
            "x04",
            "mixed",
            "Did the Meta lookalike test hit its CPL target?",
            f"No. It ran at {m.money(meta.cpl)} per lead ({meta.leads} leads on "
            f"{m.money(meta.spend)}) against a $150 target, above the $225 stop rule, so it was "
            f"stopped on 16 June.",
            ["brief_c05", "pm_meta_test", T + "ad_spend_daily", T + "leads"],
            {"cpl_usd": meta.cpl, "target_cpl_usd": 150},
        )
    )

    items.append(
        _item(
            "x05",
            "mixed",
            "Did the September webinar beat its registration goal?",
            f"{'Yes' if s6.registrations >= 350 else 'No'}: {s6.registrations} registrations "
            f"against a goal of 350.",
            ["brief_c06", T + "webinar_registrations"],
            {"registrations": s6.registrations, "goal": 350},
        )
    )

    s01 = m.sequence_stats(w, "S01", date(2026, 7, 1))
    s02 = m.sequence_stats(w, "S02", date(2026, 7, 1))
    items.append(
        _item(
            "x06",
            "mixed",
            "Is the short outbound sequence beating the long one, and what did "
            "the team plan to do about it?",
            f"Yes on replies: since 1 July S02 (4 steps) has a {s02.reply_rate}% reply rate and "
            f"{s02.meeting_rate}% meeting rate, against {s01.reply_rate}% and "
            f"{s01.meeting_rate}% for S01. At the 31 August review the team kept the 50/50 "
            f"split until the end of October to confirm meeting rate, then planned to switch "
            f"to the short sequence.",
            ["pb_outreach", "mtg_2026_08_31", T + "apollo_sequence_enrollments"],
            {"s01_reply_rate_pct": s01.reply_rate, "s02_reply_rate_pct": s02.reply_rate},
        )
    )

    items.append(
        _item(
            "x07",
            "mixed",
            "How did LinkedIn Prospecting's October CPL compare with its target?",
            f"{m.money(oct_c01.cpl)} in October against a $220 target, "
            f"{'above' if oct_c01.cpl > 220 else 'below'} target, as the campaign absorbed "
            f"Retargeting's budget.",
            ["brief_c01", "mtg_2026_10_06", T + "ad_spend_daily", T + "leads"],
            {"cpl_usd": oct_c01.cpl, "target_cpl_usd": 220},
        )
    )

    part = m.paid_cpl(w, date(2026, 7, 1), date(2026, 8, 31), ["C09"])
    items.append(
        _item(
            "x08",
            "mixed",
            "Did the Brightlane partnership hit its CPL target?",
            f"{'Yes' if part.cpl <= 175 else 'No'}: {part.leads} leads for $12,000, a CPL of "
            f"{m.money(part.cpl)} against a $175 target.",
            ["brief_c09", "mtg_2026_08_31", T + "leads", T + "ad_spend_daily"],
            {"cpl_usd": part.cpl, "target_cpl_usd": 175},
        )
    )

    q2 = m.paid_cpl(w, date(2026, 4, 1), date(2026, 6, 30))
    items.append(
        _item(
            "x09",
            "mixed",
            "Did blended paid CPL stay under the Q2 goal set at the kickoff?",
            f"{'Yes' if q2.cpl < 110 else 'No'}: Q2 blended paid CPL was {m.money(q2.cpl)} against "
            f"a goal of under $110.",
            ["mtg_2026_04_06", T + "ad_spend_daily", T + "leads"],
            {"cpl_usd": q2.cpl, "goal_usd": 110},
        )
    )

    items.append(
        _item(
            "x10",
            "mixed",
            "Why was attendance higher at the September webinar than in June?",
            f"Attendance rose from {s7.attendance_rate}% to {s6.attendance_rate}%. June sent one "
            f"reminder and had a beginner topic with an internal speaker; September followed the "
            f"updated playbook with three reminders, a practical topic and a customer speaker.",
            ["pm_webinar_jun", "pm_webinar_sep", "pb_webinar", T + "webinar_registrations"],
            {"jun_attendance_pct": s7.attendance_rate, "sep_attendance_pct": s6.attendance_rate},
        )
    )

    jun_direct = len(m.leads(w, date(2026, 6, 1), date(2026, 6, 30), channel="direct"))
    jul_direct = len(m.leads(w, date(2026, 7, 1), date(2026, 7, 31), channel="direct"))
    items.append(
        _item(
            "x11",
            "mixed",
            "Why did direct leads jump in July 2026?",
            f"Direct leads went from {jun_direct} in June to {jul_direct} in July because about "
            f"{bug} Google Search leads lost their UTMs between 8 and 21 July and were recorded "
            f"as direct.",
            ["pm_utm_incident", T + "leads"],
            {"jun_direct": jun_direct, "jul_direct": jul_direct, "misattributed_leads": bug},
        )
    )

    c02 = m.paid_cpl(w, cat.START, date(2026, 9, 30), ["C02"])
    items.append(
        _item(
            "x12",
            "mixed",
            "Should we restart LinkedIn Retargeting?",
            f"The data supports it: from April to September Retargeting ran at "
            f"{m.money(c02.cpl)} per lead, under its $90 target, while the Prospecting budget "
            f"that replaced it cost {m.money(oct_c01.cpl)} per lead in October. The team decided "
            f"on 27 October to restart it once new creative clears review, aiming for 3 November.",
            ["mtg_2026_10_27", "brief_c02", T + "ad_spend_daily", T + "leads"],
            {"c02_cpl_usd": c02.cpl, "c01_oct_cpl_usd": oct_c01.cpl},
        )
    )

    c01_spend = m.spend(w, cat.START, cat.END, ["C01"])
    c01_won = m.win_rate(w, campaign_id="C01").won_value
    roas = round(c01_won / c01_spend, 2)
    items.append(
        _item(
            "x13",
            "mixed",
            "What is ROAS for LinkedIn Prospecting from April to October 2026?",
            f"About {roas}x: {m.money(c01_won)} of won deals sourced from the campaign over "
            f"{m.money(c01_spend)} of spend, using the glossary definition (won deal value from "
            f"the source campaign divided by its spend).",
            ["pb_metrics_glossary", T + "pipedrive_deals", T + "ad_spend_daily"],
            {"roas": roas, "won_value_usd": c01_won, "spend_usd": c01_spend},
        )
    )
    return items


def build_evalset(w: World) -> list[Item]:
    return docs_slice(w) + hard_docs_slice(w) + data_slice(w) + mixed_slice(w)
