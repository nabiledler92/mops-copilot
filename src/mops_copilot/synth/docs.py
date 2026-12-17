"""Render the team's documents: campaign briefs, post-mortems, playbooks and
meeting notes. Every number in them is computed from the generated tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from mops_copilot.synth import catalog as cat
from mops_copilot.synth import metrics as m
from mops_copilot.synth.world import World

P = cat.person


@dataclass(frozen=True)
class Doc:
    doc_id: str
    doc_type: str  # brief | post_mortem | playbook | meeting_notes
    title: str
    date: date
    author: str
    body: str
    campaign_ids: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        camps = ", ".join(self.campaign_ids)
        return (
            f"---\ndoc_id: {self.doc_id}\ndoc_type: {self.doc_type}\ntitle: {self.title}\n"
            f"date: {self.date.isoformat()}\nauthor: {self.author}\n"
            f"campaign_ids: [{camps}]\n---\n\n# {self.title}\n\n{self.body.strip()}\n"
        )


def d(x: date) -> str:
    return f"{x.day} {x:%B %Y}"


def briefs(w: World) -> list[Doc]:
    out = []
    for c in cat.CAMPAIGNS:
        lines = [
            f"**Owner:** {P(c.owner)}  ",
            f"**Channel:** {c.channel}  ",
            f"**Planned dates:** {d(c.start)} to "
            f"{d(cat.META_PLANNED_END if c.campaign_id == 'C05' else c.end)}",
            "",
            "## Objective",
            c.objective,
            "",
            "## Audience",
            c.audience,
            "",
            "## Budget and targets",
        ]
        if c.kind == "partner":
            lines.append(
                "- Fixed sponsorship fee of $12,000 paid to Brightlane, booked evenly "
                "across July and August."
            )
        elif c.daily_budget:
            lines.append(f"- Daily budget: {m.money(c.daily_budget)}.")
        else:
            lines.append("- No paid media budget; cost is team time and tooling.")
        if c.target_cpl:
            lines.append(f"- Target cost per lead: {m.money(c.target_cpl)}.")
        if c.campaign_id in cat.WEBINARS:
            wb = cat.WEBINARS[c.campaign_id]
            lines += [
                f"- Registration goal: {wb.goal}.",
                f"- Live session on {d(wb.event_date)}, presented by {wb.speaker}.",
                f"- Reminder emails planned: {wb.reminders}.",
            ]
        if c.campaign_id == "C05":
            lines.append(
                "- Stop rule: if CPL is above $225 after four weeks, stop the test "
                "early and move the budget back to LinkedIn."
            )
        if c.campaign_id == "C02":
            lines.append(
                "- Creative is refreshed when LinkedIn frequency passes 8 per member per month."
            )
        lines += [
            "",
            "## How we will measure it",
            "Leads, cost per lead and sales-qualified leads, as defined in the metrics "
            "glossary (pb_metrics_glossary).",
        ]
        out.append(
            Doc(
                f"brief_{c.campaign_id.lower()}",
                "brief",
                f"Campaign brief: {c.name}",
                c.start - timedelta(days=7),
                P(c.owner),
                "\n".join(lines),
                [c.campaign_id],
            )
        )
    return out


def playbooks(w: World) -> list[Doc]:
    paid = ", ".join(cat.PAID_MEDIA)
    glossary = f"""
Use these definitions in every report, so the same number means the same thing everywhere.

## Cost per lead (CPL)
Paid media spend divided by new leads attributed to the same campaigns, both counted by
calendar date. Paid media campaigns are {paid}. Webinar campaigns are left out of CPL
even though they have LinkedIn promotion spend; they report cost per registration.
"Blended paid CPL" means CPL across all paid media campaigns together.

## Cost per registration
Webinar promotion spend divided by registrations for that webinar.

## Attendance rate
Registrants who attended the live session divided by registrations.

## Reply rate and meeting rate
For an outreach sequence: contacts who replied (or booked a meeting) divided by contacts
enrolled in the period.

## Win rate
Deals won divided by deals closed (won plus lost) in the period, by close date. Open
deals are not counted.

## Pipeline
Total value of open deals in the CRM.

## ROAS (return on ad spend)
Value of won deals whose source campaign is a paid campaign, divided by that campaign's
spend over the same period.

## Lead statuses
See the lead lifecycle playbook (pb_lead_lifecycle).
"""
    lifecycle = f"""
Every lead has one status.

- **new**: created, not yet reviewed.
- **mql** (marketing-qualified lead): fits the target profile (RevOps, Marketing Ops or
  Sales Ops role at a 200-5,000 employee company) and has shown interest, such as a demo
  request, a webinar attendance or two content downloads in 30 days.
- **sql** (sales-qualified lead): accepted by an SDR after a discovery call. An SQL
  becomes a deal in the CRM, usually within one to four weeks.
- **disqualified**: students, competitors, consultants and companies outside the profile.

SDRs must follow up on an MQL within one business day. Owner: {P("lena")}.
"""
    webinar = f"""
Updated after the June webinar post-mortem (pm_webinar_jun).

1. Pick a practical, problem-focused topic. Avoid beginner overviews.
2. Book an outside speaker, ideally a customer, at least six weeks ahead.
3. Start promotion four weeks before the live date: newsletter first, then LinkedIn.
4. Send three reminder emails: one day before, one hour before and when the session
   goes live.
5. Enrol every attendee in a follow-up sequence within a day of the event.
6. Write a post-mortem within three weeks.

Owner: {P("sam")}.
"""
    outreach = f"""
SDR outbound runs on sequences in Apollo.

- **S01 Ops leaders - 7 steps** has been the default since April.
- From 1 July we run an A/B test: new prospects are split evenly between S01 and
  **S02 Ops leaders - 4 steps (short)**, which has shorter emails and ends after four
  touches.
- Success metric: reply rate. Secondary metric: meeting rate.
- Review after eight weeks at the end-of-August marketing sync.

Owner: {P("arjun")}.
"""
    return [
        Doc(
            "pb_metrics_glossary",
            "playbook",
            "Metrics glossary",
            date(2026, 3, 20),
            P("lena"),
            glossary,
        ),
        Doc(
            "pb_lead_lifecycle",
            "playbook",
            "Lead lifecycle and MQL definition",
            date(2026, 3, 20),
            P("lena"),
            lifecycle,
        ),
        Doc(
            "pb_webinar",
            "playbook",
            "Webinar playbook",
            date(2026, 7, 1),
            P("sam"),
            webinar,
            ["C06", "C07"],
        ),
        Doc(
            "pb_outreach",
            "playbook",
            "Outbound sequence playbook",
            date(2026, 6, 29),
            P("arjun"),
            outreach,
        ),
    ]


def post_mortems(w: World) -> list[Doc]:
    meta = cat.CAMPAIGN_BY_ID["C05"]
    meta_cpl = m.paid_cpl(w, meta.start, meta.end, ["C05"])
    meta_sql = sum(1 for r in m.leads(w, meta.start, meta.end, ["C05"]) if r["status"] == "sql")
    pm_meta = f"""
**Campaign:** C05 Meta Lookalike Test, {d(meta.start)} to {d(meta.end)} (planned to
{d(cat.META_PLANNED_END)}).

## Results
- Spend: {m.money(meta_cpl.spend)}
- Leads: {meta_cpl.leads}
- CPL: {m.money(meta_cpl.cpl)} against a target of {m.money(meta.target_cpl or 0)}
- Sales-qualified leads so far: {meta_sql}

## Why we stopped early
CPL stayed well above the $225 stop rule after the first four weeks, and the leads were
mostly students and consultants, so we stopped on {d(meta.end)} and moved the budget back
to LinkedIn.

## Lessons
- Lookalikes of closed-won contacts are too broad on Meta for a niche B2B role.
- Click-through looked healthy, but form conversion was under 1%.
- We will not restart Meta without a new offer built for that audience.
"""
    out = [
        Doc(
            "pm_meta_test",
            "post_mortem",
            "Post-mortem: Meta lookalike test",
            date(2026, 6, 19),
            P("daniel"),
            pm_meta,
            ["C05"],
        )
    ]

    def webinar_pm(cid: str, written: date, extra: str) -> Doc:
        wb = cat.WEBINARS[cid]
        s = webinar_stats = m.webinar_stats(w, cid)
        sources = "\n".join(f"  - {k.replace('_', ' ')}: {v}" for k, v in s.by_source.items())
        body = f"""
**Webinar:** {wb.title}, live on {d(wb.event_date)}.

## Results
- Registrations: {s.registrations} against a goal of {wb.goal}
- Attended live: {s.attended} ({s.attendance_rate}% attendance)
- New contacts added to the database: {s.new_contacts}
- LinkedIn promotion spend: {m.money(s.promo_spend)}, or
  {m.money2(webinar_stats.cost_per_registration)} per registration
- Registrations by source:
{sources}

{extra}
"""
        return Doc(
            f"pm_webinar_{wb.event_date:%b}".lower(),
            "post_mortem",
            f"Post-mortem: {wb.title} webinar",
            written,
            P("sam"),
            body,
            [cid],
        )

    jun = m.webinar_stats(w, "C07")
    out.append(
        webinar_pm(
            "C07",
            date(2026, 6, 18),
            f"""
## What went wrong
- Only one reminder email, sent the day before. Attendance was {jun.attendance_rate}%.
- The beginner topic drew a broad audience and few ops leaders.
- Promotion started four weeks out but the speaker was confirmed late, so the first
  newsletter went out without a speaker name.

## What we will change next time
Send three reminders, pick a practical topic with an outside speaker, and enrol attendees
in a follow-up sequence. These changes are now in the webinar playbook (pb_webinar).
""",
        )
    )

    sep = m.webinar_stats(w, "C06")
    followup = m.sequence_stats(w, "S03", as_of=date(2026, 10, 2))
    li_regs = sep.by_source.get("linkedin", 0)
    out.append(
        webinar_pm(
            "C06",
            date(2026, 10, 5),
            f"""
## What worked
- We followed the updated playbook: three reminders, a customer speaker and a practical
  topic. Attendance rose from {jun.attendance_rate}% in June to {sep.attendance_rate}%.
- The newsletter was the biggest source of registrations, at no media cost.
- Follow-up sequence S03 (as of 2 October): {followup.enrolled} attendees enrolled,
  {followup.replied} replies ({followup.reply_rate}%) and {followup.meetings} meetings booked.

## What to change
- LinkedIn promotion cost {m.money2(sep.promo_spend / li_regs if li_regs else 0)} per
  LinkedIn-sourced registration, against nothing for email. Next time, cut LinkedIn
  promotion and add a second newsletter send.
- Partner promotion added few registrations; drop it unless the partner co-hosts.

## Answer to "what did we learn"
Practical topics with a customer speaker and three reminders roughly
{"doubled" if sep.registrations >= 1.8 * jun.registrations else "clearly grew"}
registrations and lifted attendance, and a fast follow-up sequence turns attendees into
meetings.
""",
        )
    )

    bug = w.truth["lead_attribution_truth"]
    brand = sum(1 for r in bug if r["true_campaign_id"] == "C03")
    nonbrand = len(bug) - brand
    g_start, g_end = cat.UTM_BUG_START, cat.UTM_BUG_END
    g_spend = m.spend(w, g_start, g_end, ["C03", "C04"])
    reported = len(m.leads(w, g_start, g_end, ["C03", "C04"]))
    true_leads = reported + len(bug)
    reported_line = (
        "No leads in the window were attributed to Google, so Google CPL could not be "
        "computed for those two weeks."
        if reported == 0
        else f"Only {reported} leads were attributed to Google, so reported CPL was "
        f"{m.money(g_spend / reported)}."
    )
    pm_utm = f"""
**Owner:** {P("lena")}
**Window affected:** {d(g_start)} to {d(g_end)}

## What happened
A tag manager change published on 7 July rewrote the redirect after the demo request
form and dropped the URL's query string. Leads from Google Search ads arrived with no
UTM parameters, so the CRM recorded them as **direct** with no campaign.

## Impact
- About {len(bug)} Google Search leads were recorded as direct ({brand} brand,
  {nonbrand} non-brand).
- Google spend in the window: {m.money(g_spend)}. {reported_line} Counting the
  misattributed leads, true Google CPL in the window was about
  {m.money(g_spend / true_leads)}.
- July Google Search CPL in dashboards will look inflated, and direct leads look high.

## Fix
Rolled back the redirect rule on 22 July and added a daily check that alerts when more
than 20% of paid leads arrive without UTMs.

## Decision
We will not backfill the CRM records, because we cannot match each lead to a click with
certainty. Reports covering July should note this incident.
"""
    out.append(
        Doc(
            "pm_utm_incident",
            "post_mortem",
            "Incident post-mortem: lost UTMs on Google leads in July",
            date(2026, 7, 24),
            P("lena"),
            pm_utm,
            ["C03", "C04"],
        )
    )
    return out


def meeting_notes(w: World) -> list[Doc]:
    def note(day: date, body: str, camps: list[str] | None = None) -> Doc:
        attendees = ", ".join(P(k) for k in ("maya", "daniel", "lena", "sam", "arjun", "chloe"))
        return Doc(
            f"mtg_{day:%Y_%m_%d}",
            "meeting_notes",
            f"Marketing weekly sync, {d(day)}",
            day,
            P("lena"),
            f"**Attendees:** {attendees}\n\n{body}",
            camps or [],
        )

    out = []
    out.append(
        note(
            date(2026, 4, 6),
            f"""
## Q2 kickoff
- Paid media is running: LinkedIn Prospecting ($600/day), LinkedIn Retargeting
  ($400/day), Google Brand ($150/day) and Google Non-brand ($350/day).
- Goal for Q2: keep blended paid CPL under $110.
- {P("sam")} to plan a June webinar. {P("daniel")} to scope a Meta test in May.
""",
            ["C01", "C02", "C03", "C04"],
        )
    )

    out.append(
        note(
            date(2026, 5, 4),
            f"""
## Updates
- Meta lookalike test (C05) starts 6 May at $250/day, target CPL $150, with a stop rule at
  $225 after four weeks.
- June webinar "Marketing Data 101" set for 11 June; promotion starts 14 May.
- April blended paid CPL was {m.money(m.monthly_paid_cpl(w, 4).cpl)}.
""",
            ["C05", "C07"],
        )
    )

    meta = m.paid_cpl(w, date(2026, 5, 6), date(2026, 6, 16), ["C05"])
    jun = m.webinar_stats(w, "C07")
    out.append(
        note(
            date(2026, 6, 22),
            f"""
## Meta test
Stopped on 16 June. CPL was {m.money(meta.cpl)} on {meta.leads} leads. Budget is back on
LinkedIn. Post-mortem: pm_meta_test.

## June webinar debrief
{jun.registrations} registrations against a goal of 300, {jun.attendance_rate}% attendance.
{P("sam")} is updating the webinar playbook. Post-mortem: pm_webinar_jun.

## Next
SDR team starts an A/B test of a short 4-step sequence on 1 July ({P("arjun")}).
""",
            ["C05", "C07"],
        )
    )

    s01 = m.sequence_stats(w, "S01", date(2026, 7, 1), date(2026, 7, 26))
    s02 = m.sequence_stats(w, "S02", date(2026, 7, 1), date(2026, 7, 26))
    out.append(
        note(
            date(2026, 7, 27),
            f"""
## Tracking incident
Google leads lost their UTMs from 8 to 21 July and landed as direct. Fixed 22 July. July
Google CPL will look high in reports. Details in pm_utm_incident.

## Sequence A/B test, early read (enrolled since 1 July)
S01: {s01.enrolled} enrolled, {s01.reply_rate}% reply rate. S02: {s02.enrolled} enrolled,
{s02.reply_rate}% reply rate. Too early to call.

## Partner
Brightlane co-marketing went live 1 July ({P("chloe")}).
""",
            ["C03", "C04", "C09"],
        )
    )

    s01 = m.sequence_stats(w, "S01", date(2026, 7, 1), date(2026, 8, 30))
    s02 = m.sequence_stats(w, "S02", date(2026, 7, 1), date(2026, 8, 30))
    sep_regs = sum(
        1
        for r in w.tables["webinar_registrations"]
        if r["campaign_id"] == "C06" and r["registered_date"] <= date(2026, 8, 30)
    )
    partner = m.paid_cpl(w, date(2026, 7, 1), date(2026, 8, 31), ["C09"])
    out.append(
        note(
            date(2026, 8, 31),
            f"""
## Sequence A/B test, eight-week review
Since 1 July, S02 (short) has a {s02.reply_rate}% reply rate on {s02.enrolled} contacts,
against {s01.reply_rate}% for S01 on {s01.enrolled}. {P("arjun")} recommends keeping the
50/50 split until the end of October to confirm the meeting rate, then switching.

## September webinar
{sep_regs} registrations so far against a goal of 350, with the live date on 17 September.

## Partner wrap-up
Brightlane co-marketing ends today: {partner.leads} leads for $12,000, a CPL of
{m.money(partner.cpl)}.
""",
            ["C06", "C09"],
        )
    )

    sep = m.webinar_stats(w, "C06")
    out.append(
        note(
            date(2026, 9, 21),
            f"""
## September webinar results
"Fixing Pipeline Attribution" drew {sep.registrations} registrations (goal 350) and
{sep.attendance_rate}% attendance. Attendees were enrolled in follow-up sequence S03 on
18-19 September. Full post-mortem to follow.
""",
            ["C06"],
        )
    )

    out.append(
        note(
            date(2026, 10, 6),
            f"""
## LinkedIn Retargeting paused
The refreshed retargeting creative was rejected in LinkedIn's ad review on 5 October, and
the old creative had passed our frequency limit. {P("maya")} decided to pause LinkedIn
Retargeting (C02) from today rather than keep running fatigued ads.

## Budget
To protect lead volume, the $400/day from Retargeting moves into LinkedIn Prospecting
(C01), which goes to $1,000/day. Risk: Prospecting leads cost far more than Retargeting
leads, so expect blended CPL to rise until Retargeting is back.

## Actions
- {P("daniel")}: rework the creative and resubmit for review.
""",
            ["C01", "C02"],
        )
    )

    cut = date(2026, 10, 26)
    sep_cpl, oct_cpl = m.monthly_paid_cpl(w, 9), m.monthly_paid_cpl(w, 10, until=cut)
    sep_c02 = m.monthly_paid_cpl(w, 9, ["C02"])
    oct_c01 = m.monthly_paid_cpl(w, 10, ["C01"], until=cut)
    out.append(
        note(
            date(2026, 10, 27),
            f"""
## October CPL review (1-26 October)
- Blended paid CPL: {m.money(oct_cpl.cpl)}, up from {m.money(sep_cpl.cpl)} in September
  ({m.pct_change(sep_cpl.cpl, oct_cpl.cpl):+}%).
- Spend is about flat, but leads are down: {oct_cpl.leads} paid leads so far.
- In September, Retargeting delivered {sep_c02.leads} leads at {m.money(sep_c02.cpl)} each.
  Since the pause, the extra budget in Prospecting is buying leads at
  {m.money(oct_c01.cpl)} each.

## Decision
Restart Retargeting once the new creative clears review, aiming for 3 November.
{P("daniel")} to report the November CPL at the first sync of the month.
""",
            ["C01", "C02"],
        )
    )
    return out


def build_docs(w: World) -> list[Doc]:
    docs = briefs(w) + playbooks(w) + post_mortems(w) + meeting_notes(w)
    return sorted(docs, key=lambda x: (x.date, x.doc_id))
