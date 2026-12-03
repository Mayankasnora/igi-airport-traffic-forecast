"""Verified event calendar for IGI Airport (one-off shocks, capacity changes, competition).

Writes data/raw/events_calendar.csv. Every event has two sources. Researched Dec 2026.
model_treatment:
  step         -> dummy = share of month affected in the first month, 1 afterwards (permanent change)
  pulse        -> dummy = share of the month inside [start, end] (temporary shock)
  context_only -> no dummy (capacity/context; documented for capacity planning)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

E = [
    dict(event_id="jet_airways_collapse", event="Jet Airways suspends all operations (never resumed)",
         start_date="2019-04-17", end_date="", category="airline_shock", segments="domestic;international",
         direction="down", model_treatment="step", dummy_column="ev_jet_airways", confidence="verified",
         source_1="https://www.aljazeera.com/economy/2019/4/17/indias-debt-ridden-jet-airways-suspends-all-operations",
         source_2="https://aviationweek.com/air-transport/airports-networks/why-jet-airways-has-temporarily-suspended-all-flights",
         notes="Explains the 2019 dip (CY2019 -2.0%). Use in the pre-COVID counterfactual."),
    dict(event_id="go_first_suspension", event="Go First suspends operations (insolvency; never resumed)",
         start_date="2023-05-03", end_date="2023-06-30", category="airline_shock", segments="domestic",
         direction="down", model_treatment="pulse", dummy_column="ev_go_first", confidence="verified",
         source_1="https://www.deccanherald.com/business/go-first-extends-suspension-of-flight-operations-till-may-26-1219643.html",
         source_2="https://theprint.in/economy/go-first-crisis-flyers-left-stranded-at-delhi-airport-as-airline-fails-to-inform-them/1553086",
         notes="Delhi and Mumbai were its main bases (180-185 daily flights). Pulse window May-Jun 2023, until other airlines "
               "absorbed the capacity. Matches the Jun 2023 domestic movements anomaly (-3.6%)."),
    dict(event_id="fourth_runway_open", event="4th runway (11R/29L) and Eastern Cross Taxiway operational",
         start_date="2023-07-14", end_date="", category="capacity", segments="all", direction="capacity_up",
         model_treatment="context_only", dummy_column="", confidence="verified",
         source_1="https://pib.gov.in/PressReleasePage.aspx?PRID=1939538",
         source_2="https://www.businesstoday.in/amp/industry/aviation/story/in-a-first-for-india-delhi-airport-gets-a-fourth-runwayan-elevated-taxiway-389806-2023-07-14",
         notes="Officials cited ~1,400-1,500 movements/day rising toward ~2,000/day (figures vary by source)."),
    dict(event_id="t1_expansion", event="Expanded Terminal 1 (Phase 3A) inaugurated; airport capacity ~100 MPPA",
         start_date="2024-03-01", end_date="", category="capacity", segments="domestic", direction="capacity_up",
         model_treatment="context_only", dummy_column="", confidence="verified (month only)",
         source_1="https://www.gmrgroup.in/media/prime-minister-shri-narendra-modi-inaugurates-delhi-airport39s--expanded-integrated-terminal-1.aspx",
         source_2="https://gulfnews.com/world/asia/india/delhi-airport-s-expanded-terminal-1-to-begin-full-operations-on-april-15-2025-1.500067325",
         notes="Inaugurated in March 2024 (day not verified). T1 capacity is 40 MPPA. T1 started operating in Aug 2024, with full "
               "operations from 15 Apr 2025."),
    dict(event_id="runway_1028_temp_closure",
         event="Runway 10/28 temporary closure (arrival capacity 45 -> 31-32 per hour), halted after congestion",
         start_date="2025-04-01", end_date="2025-05-07", category="capacity_disruption", segments="all",
         direction="delays", model_treatment="context_only", dummy_column="",
         confidence="partial (exact start/end days not verified)",
         source_1="https://www.businesstoday.in/india/story/delhi-airport-halts-runway-upgrades-amid-widespread-flight-delays-472924-2025-04-21",
         source_2="https://theprint.in/india/delhi-airport-to-reopen-runway-rw-10-28-in-may-1st-week-amid-traffic-congestion/2596709",
         notes="Mainly caused delays, with no clear volume effect. The Ministry ordered the runway reopened on 21 Apr 2025."),
    dict(event_id="t2_renovation", event="Terminal 2 closed for renovation (flights moved to T1)",
         start_date="2025-04-15", end_date="2025-10-25", category="capacity", segments="domestic",
         direction="capacity_down", model_treatment="context_only", dummy_column="", confidence="verified",
         source_1="https://www.business-standard.com/industry/aviation/delhi-airport-terminal-2-reopens-october-26-2025-125091500699_1.html",
         source_2="https://www.newsonair.gov.in/upgraded-terminal-2-at-delhis-igi-airport-to-reopen-on-october-26",
         notes="Reopened on the night of 25-26 Oct 2025, with ~120 daily domestic flights returning to T2."),
    dict(event_id="pakistan_airspace_closure", event="Pakistan closes its airspace to Indian airlines (renewed monthly)",
         start_date="2025-04-24", end_date="", category="airspace", segments="international", direction="down",
         model_treatment="step", dummy_column="ev_pak_airspace",
         confidence="verified start; latest extension not verified",
         source_1="https://skift.com/2025/04/28/airlines-on-how-pakistan-airspace-closure-will-impact-operations/",
         source_2="https://blog.wego.com/pakistan-extends-airspace-ban-on-indian-aircraft/",
         notes="Longer routes to Europe and North America for Indian carriers, with Air India the worst hit. Extensions are reported "
               "into at least mid-2026; check the current NOTAM."),
    dict(event_id="operation_sindoor_closures",
         event="Operation Sindoor: civil operations suspended at up to 32 northern/western airports",
         start_date="2025-05-07", end_date="2025-05-15", category="geopolitical_shock", segments="domestic",
         direction="down", model_treatment="pulse", dummy_column="ev_op_sindoor", confidence="verified",
         source_1="https://www.outlookindia.com/traveller/operation-sindoor-32-airports-closed-flights-cancelled-amid-tensions-full-list-here",
         source_2="https://gulfnews.com/world/asia/india/india-strikes-on-pakistan-over-200-flights-cancelled-18-airports-shut-after-operation-sindoor-1.500118904",
         notes="Delhi itself stayed open, but routes to the closed airports were cancelled. Matches the May 2025 domestic "
               "passengers anomaly (-5.7%)."),
    dict(event_id="ai171_widebody_cuts", event="Air India AI171 crash (12 Jun) and 15% cut in widebody international flights",
         start_date="2025-06-12", end_date="2025-07-15", category="airline_shock", segments="international",
         direction="down", model_treatment="pulse", dummy_column="ev_ai_widebody_cuts", confidence="verified",
         source_1="https://www.businesstoday.in/india/story/painful-but-necessary-air-india-to-cut-widebody-international-flights-by-15-to-stabilise-ops-480937-2025-06-19",
         source_2="https://skift.com/2025/07/15/air-india-to-bring-back-some-international-flights-but-makes-other-cuts/",
         notes="Delhi routes cut (e.g. Toronto, Chicago, Paris), with partial restoration from 16 Jul 2025."),
    dict(event_id="runway_1028_upgrade",
         event="Runway 10/28 closed for CAT-III upgrade (~114 daily flights cancelled, ~7.5%)",
         start_date="2025-06-15", end_date="2025-10-25", category="capacity_disruption",
         segments="domestic;international", direction="down", model_treatment="pulse", dummy_column="ev_runway_1028",
         confidence="verified",
         source_1="https://www.deccanherald.com/india/delhi/airlines-to-cancel-114-daily-flights-for-3-months-due-to-delhi-airport-runway-upgradation-work-3574771",
         source_2="https://infralive.com/web/delhi-airport-operator-reports-7-5-decline-in-q2-traffic-heres-why/",
         notes="GMR attributes the Q2 FY26 (Jul-Sep 2025) -7.5% to airspace conditions plus this closure. The upgraded runway "
               "was operational from 26 Oct 2025. Matches the Aug 2025 domestic movements anomaly (-5.5%)."),
    dict(event_id="indigo_fdtl_disruption",
         event="IndiGo mass cancellations after new crew duty (FDTL) rules; Delhi hardest hit",
         start_date="2025-12-02", end_date="2025-12-10", category="airline_shock", segments="domestic",
         direction="down", model_treatment="pulse", dummy_column="ev_indigo_fdtl",
         confidence="verified (start day approximate)",
         source_1="https://www.aljazeera.com/economy/2025/12/7/indigo-chaos-why-is-indias-largest-airline-canceling-hundreds-of-flights",
         source_2="https://www.businesstoday.in/latest/corporate/story/indigo-flight-chaos-750-flight-cancellations-dgca-steps-in-heres-what-we-know-so-far-505289-2025-12-05",
         notes="Over 1,000 cancellations on 5 Dec 2025, when all IndiGo domestic departures from Delhi were cancelled. "
               "DGCA granted a temporary FDTL exemption."),
    dict(event_id="noida_airport_open", event="Noida International Airport (Jewar) starts commercial flights",
         start_date="2026-06-15", end_date="", category="competition", segments="domestic", direction="down",
         model_treatment="step", dummy_column="ev_noida_open",
         confidence="consistent across news reports; not checked against an official release",
         source_1="https://en.wikipedia.org/wiki/Noida_International_Airport",
         source_2="https://www.republicworld.com/amp/india/noida-international-airport-in-jewar-to-start-commercial-flights-from-june-15",
         notes="Domestic only at launch (IndiGo, Akasa). India Ratings flags it as a possible drag on Delhi domestic traffic, "
               "though with a small initial impact. Use as a scenario lever."),
]


def event_dummies(events, index):
    """Monthly dummies: share of each month affected (pulse) or 1 from start onwards (step)."""
    out = pd.DataFrame(index=index)
    for _, e in events[events.model_treatment.isin(["step", "pulse"])].iterrows():
        start = pd.Timestamp(e.start_date)
        end = pd.Timestamp(e.end_date) if e.end_date else index.max() + pd.offsets.MonthEnd(0)
        col = pd.Series(0.0, index=index)
        for m in index:
            m_end = m + pd.offsets.MonthEnd(0)
            overlap = (min(end, m_end) - max(start, m)).days + 1
            col[m] = max(0, overlap) / m.days_in_month
        out[e.dummy_column] = col.round(3)
    return out


if __name__ == "__main__":
    ev = pd.DataFrame(E).fillna("")
    ev.to_csv(ROOT / "data" / "raw" / "events_calendar.csv", index=False)
    print(ev[["event_id", "start_date", "end_date", "model_treatment", "dummy_column"]].to_string())
    d = event_dummies(ev, pd.date_range("2016-01-01", "2027-12-01", freq="MS"))
    print(d[(d > 0).any(axis=1)].loc["2019-03":"2019-05"].to_string())
    print(d.loc["2025-04":"2025-12"].to_string())
