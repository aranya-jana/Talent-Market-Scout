from __future__ import annotations

import json
import uuid

import streamlit as st
from agent import MarketBrief, resume_run, start_run


st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

st.markdown(
    """
    <style>
    :root {
      --canvas: #080d15;
      --panel: #101824;
      --panel-soft: #131e2c;
      --line: #263548;
      --muted: #99a9bb;
      --text: #ecf3fa;
      --teal: #5eead4;
      --coral: #ff6978;
    }

    /* ---------- base ---------- */
    html, body, [data-testid="stAppViewContainer"] {
      background: radial-gradient(ellipse at 78% -15%, #16323a 0, transparent 34%), var(--canvas);
      color: var(--text);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppViewContainer"] .main .block-container {
      max-width: 1500px; padding-top: 2.1rem; padding-bottom: 4rem;
    }
    h1, h2, h3, p, label { color: var(--text); }

    /* ---------- sidebar (no wrapper box) ---------- */
    [data-testid="stSidebar"] { background: #0b121c; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] section { padding-top: 1.4rem; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { font-size: .8rem; line-height: 1.5; }
    [data-testid="stSidebar"] code {
      background: #172231; color: var(--teal); padding: .1rem .35rem; border-radius: 5px;
    }

    /* ---------- hero ---------- */
    .hero-wrap { display:flex; align-items:center; justify-content:space-between; gap:2rem; margin: .4rem 0 2rem; }
    .hero-kicker { color:var(--teal); text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:750; margin-bottom:.5rem; }
    .hero-title { font-size:2.55rem; line-height:1.1; font-weight:780; letter-spacing:-.03em; margin:0; color:#f5f8fc; }
    .hero-subtitle { color:var(--muted); font-size:1rem; margin:.72rem 0 0; max-width:760px; }
    .hero-badge { white-space:nowrap; border:1px solid #28504e; background:#102725; border-radius:999px; padding:.62rem .9rem; color:#a6f4e7; font-size:.78rem; font-weight:650; }

    /* ---------- cards: only containers given a key, never every Streamlit block ---------- */
    .st-key-search_card, .st-key-clarify_card, .st-key-brief_card {
      background: linear-gradient(150deg, rgba(19,30,44,.96), rgba(13,21,32,.96));
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 1.5rem 1.6rem;
    }

    /* kill the nested form box */
    [data-testid="stForm"] { border: 0 !important; padding: 0 !important; background: transparent !important; }

    /* ---------- inputs ---------- */
    [data-testid="stTextInput"] div[data-baseweb="input"],
    [data-testid="stTextInput"] div[data-baseweb="base-input"] {
      background: #172231 !important; border-color: #304156 !important; border-radius: 10px;
    }
    [data-testid="stTextInput"] input { background: transparent !important; color: var(--text); }
    [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
      border-color: var(--teal) !important; box-shadow: 0 0 0 1px var(--teal);
    }

    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
      background: #172231; border-color: #304156; border-radius: 10px; color: var(--text);
    }
    div[data-baseweb="popover"] ul { background: #172231; }

    /* ---------- slider (track/thumb color comes from theme primaryColor) ---------- */
    [data-testid="stSliderThumbValue"] { color: var(--teal); }
    [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--muted); }

    /* ---------- buttons ---------- */
    div.stButton > button, div.stFormSubmitButton > button {
      border:0; border-radius:10px; background:linear-gradient(110deg, #ff6978, #ff806d); color:#160b12;
      font-weight:750; padding:.62rem 1.05rem; min-height:2.7rem; transition:transform .15s ease, filter .15s ease;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
      filter:brightness(1.08); transform:translateY(-1px); color:#160b12;
    }

    /* ---------- metrics, tabs, misc ---------- */
    [data-testid="stMetric"] { background:linear-gradient(145deg,#131f2e,#101824); border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem; }
    [data-testid="stMetricLabel"] { color:var(--muted); font-size:.8rem; }
    [data-testid="stMetricValue"] { color:#f4f8fc; font-weight:730; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.45rem; border-bottom:1px solid var(--line); }
    [data-testid="stTabs"] button[role="tab"] { color:var(--muted); padding:.8rem 1rem; }
    [data-testid="stTabs"] button[aria-selected="true"] { color:var(--teal); border-bottom-color:var(--teal); }
    [data-testid="stAlert"] { border-radius:12px; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .section-label { color:var(--teal); font-size:.74rem; font-weight:750; letter-spacing:.12em; text-transform:uppercase; margin-bottom:.25rem; }
    .result-title { font-size:1.7rem; font-weight:740; letter-spacing:-.025em; margin:.1rem 0 .35rem; }
    .result-copy { color:var(--muted); line-height:1.65; }
    .tiny-note { color:var(--muted); font-size:.78rem; }
    .insight-kicker { color:var(--teal); text-transform:uppercase; letter-spacing:.12em; font-size:.68rem; font-weight:750; margin-bottom:.35rem; }
    .confidence-pill { display:inline-block; padding:.22rem .55rem; border-radius:999px; font-size:.72rem; font-weight:700; margin:.2rem 0 .5rem; }
    .confidence-high { color:#b6f5dc; background:#12352d; border:1px solid #286a57; }
    .confidence-medium { color:#ffe2a8; background:#3a2c12; border:1px solid #80601e; }
    .confidence-low { color:#ffd0d0; background:#3a2025; border:1px solid #84434a; }

    @media (max-width: 800px) {
      .hero-wrap { align-items:flex-start; flex-direction:column; gap:.7rem; }
      .hero-title { font-size:2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown("### 🧭 Talent Market Scout")
    st.caption("Market intelligence for hiring teams")
    st.divider()
    st.markdown("**Connected sources**")
    st.markdown("🟢  Adzuna jobs API")
    st.markdown("🟢  Gemini model")
    st.markdown("🟢  Currency reference rates")
    st.divider()
    st.caption("API keys stay in your local `.env` file or Streamlit Cloud Secrets. Never commit keys to GitHub.")
    st.caption("Market coverage varies by role and location; all figures are based on retrieved listings.")


if "run_id" not in st.session_state:
    st.session_state.run_id = str(uuid.uuid4())
if "pending" not in st.session_state:
    st.session_state.pending = False

st.markdown(
    """
    <div class="hero-wrap">
      <div>
        <div class="hero-kicker">Talent intelligence workspace</div>
        <h1 class="hero-title">Talent Market Scout</h1>
        <p class="hero-subtitle">Turn a hiring request into an evidence-backed market brief, with a human check when the request needs clarification.</p>
      </div>
      <div class="hero-badge">LIVE LISTING SIGNALS&nbsp; · &nbsp;ADZUNA + GEMINI</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=False, key="search_card"):
    st.markdown('<div class="section-label">01 / Define your search</div>', unsafe_allow_html=True)
    st.markdown("### Build a market snapshot")
    with st.form("request", clear_on_submit=False):
        role = st.text_input("Role", placeholder="e.g. Data Analyst")
        location = st.text_input("Location", placeholder="e.g. Bangalore")
        a, b, c, d = st.columns(4)
        seniority = a.selectbox("Seniority", ["Not specified", "Entry-level", "Mid-level", "Senior", "Lead"])
        work_mode = b.selectbox("Work mode", ["Any", "On-site", "Hybrid", "Remote"])
        currency_labels = {
            "INR": "INR — Indian rupee (₹)", "USD": "USD — US dollar ($)",
            "EUR": "EUR — euro (€)", "GBP": "GBP — pound sterling (£)",
            "CAD": "CAD — Canadian dollar (C$)", "AUD": "AUD — Australian dollar (A$)",
        }
        currency = c.selectbox("Preferred currency", options=list(currency_labels), format_func=currency_labels.get, index=0)
        date_options = {"All available": 0, "Past 30 days": 30, "Past 90 days": 90, "Past 180 days": 180}
        date_range_days = d.selectbox(
            "Posting date range",
            options=list(date_options.values()),
            format_func=lambda days: next(label for label, value in date_options.items() if value == days),
            index=0,
        )
        target_postings = st.select_slider("Target postings", options=[50, 100, 150, 200, 250], value=100)
        st.caption("The target is a goal, not a guarantee. The app returns the unique matching listings the API provides.")
        submitted = st.form_submit_button("🧭  Scout the market", type="primary")

if submitted:
    if not role.strip() or not location.strip():
        st.error("Enter both a role and a location to start the search.")
    else:
        st.session_state.run_id = str(uuid.uuid4())
        payload = {
            "role": role.strip(),
            "location": location.strip(),
            "seniority": "" if seniority == "Not specified" else seniority,
            "work_mode": "" if work_mode == "Any" else work_mode,
            "currency": currency,
            "date_range_days": date_range_days,
            "target_postings": target_postings,
        }
        with st.spinner("Planning the search and retrieving current Adzuna listings…"):
            result = start_run(payload, st.session_state.run_id)
        st.session_state.pending = "__interrupt__" in result
        st.session_state.result = result


if st.session_state.get("pending"):
    interrupts = st.session_state.result.get("__interrupt__", [])
    questions = interrupts[0].value.get("questions", []) if interrupts else []
    st.write("")
    with st.container(border=False, key="clarify_card"):
        st.markdown('<div class="section-label">One quick clarification</div>', unsafe_allow_html=True)
        st.subheader("Help us focus the search")
        st.caption("Your answers will resume this same research run.")
        with st.form("clarification"):
            answers = {
                item.get("field", f"answer_{i}"): st.text_input(item.get("question", str(item)), key=f"q{i}")
                for i, item in enumerate(questions)
            }
            go = st.form_submit_button("Continue search", type="primary")
        if go:
            with st.spinner("Resuming the same research run…"):
                result = resume_run(answers, st.session_state.run_id)
            st.session_state.pending = "__interrupt__" in result
            st.session_state.result = result


result = st.session_state.get("result", {})
if not st.session_state.get("pending") and result.get("brief"):
    brief = MarketBrief(**result["brief"])
    analysis = result.get("analysis", {}) or {}
    planning_errors = [note for note in result.get("error_notes", []) if "Gemini search planning" in note]

    for note in planning_errors:
        if "rate limit" in note.lower():
            st.warning("Gemini search planning was rate-limited, so direct role queries were used. This run may not demonstrate Gemini-driven search.")
        else:
            st.warning("Gemini search planning failed, so direct role queries were used. Check Run details before using this run as an assessment demo.")
    if analysis.get("llm_note"):
        st.warning("Gemini could not complete batch analysis. Deterministic metrics were used for this run; check the model name and quota.")
    elif analysis.get("gemini_batch_errors"):
        st.warning(
            f"Gemini analyzed {analysis.get('gemini_batches_succeeded', 0)} batch(es), but "
            f"{len(analysis['gemini_batch_errors'])} batch(es) failed and used deterministic metrics."
        )

    st.markdown(
        '<div class="section-label" style="margin-top:2.2rem">02 / Market snapshot</div>',
        unsafe_allow_html=True,
    )
    st.subheader(f"{brief.role} · {brief.location}")
    st.write(brief.summary)
    st.write("")

    target = int(result.get("target_postings", 100))
    employer_count = analysis.get("unique_employers", len(analysis.get("employers", [])))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Postings analyzed", f"{brief.postings_analyzed:,}", help="Unique postings returned by the selected searches.")
    k2.metric("Posted in last 30 days", f"{analysis.get('recent_30d', 0):,}")
    k3.metric("Hiring employers", f"{employer_count:,}")
    k4.metric("Hiring outlook", brief.hiring_outlook)
    st.write("")

    if brief.postings_analyzed < target:
        st.info(
            f"Target: {target:,} · Retrieved: {brief.postings_analyzed:,} unique postings after "
            f"{result.get('retry_count', 0)} search expansion(s). This reflects current API coverage, not an app result cap."
        )
    if brief.postings_analyzed < 10:
        st.warning("Very few listings were found. Treat the outlook as tentative; low API coverage does not prove the role is hard to fill.")

    brief_tab, signals_tab, json_tab, details_tab = st.tabs(["Market brief", "Market signals", "JSON export", "Run details"])
    with brief_tab:
        with st.container(border=False, key="brief_card"):
            st.markdown("### Market insights at a glance")
            st.caption("Plain-language summary of the listings found. Open each evidence panel for the source and method.")
            demand_insight, salary_insight, skills_insight = (brief.insights + [None, None, None])[:3]
            cards = st.columns(3)
            total = max(brief.postings_analyzed, 1)
            recent_count = int(analysis.get("recent_30d", 0))
            salary_count = int(analysis.get("salary_count", 0))
            salary_share = int(analysis.get("pay_share_pct", 0))
            selected_currency = str(analysis.get("currency", currency))
            confidence_labels = [
                demand_insight.confidence if demand_insight else "Low",
                salary_insight.confidence if salary_insight else "Low",
                skills_insight.confidence if skills_insight else "Low",
            ]
            card_titles = ["Demand", "Salary", "Skills"]
            for index, (column, title, confidence) in enumerate(zip(cards, card_titles, confidence_labels)):
                with column:
                    with st.container(border=True):
                        st.markdown(f'<div class="insight-kicker">{index + 1:02d} / {title}</div>', unsafe_allow_html=True)
                        st.markdown(f'<span class="confidence-pill confidence-{confidence.lower()}">Evidence: {confidence}</span>', unsafe_allow_html=True)
                        if index == 0:
                            st.metric("Unique postings", f"{brief.postings_analyzed:,}")
                            recent_share = min(recent_count / total, 1.0)
                            st.progress(recent_share, text=f"{recent_count:,} posted in the last 30 days")
                            st.caption(f"Across {employer_count:,} hiring employers in this search snapshot.")
                            evidence = demand_insight.evidence if demand_insight else ""
                            method = "Posting dates, unique IDs, and employer names from retrieved Adzuna listings."
                        elif index == 1:
                            st.metric("Listings with salary", f"{salary_count:,} of {brief.postings_analyzed:,} · {salary_share}%")
                            period_groups = analysis.get("salary_period_groups", [])
                            rough_salary = analysis.get("approx_unknown_period_salary")
                            if period_groups:
                                for group in period_groups:
                                    period = str(group.get("period", "")).capitalize()
                                    avg_min = group.get("average_min")
                                    avg_max = group.get("average_max")
                                    if avg_min is not None and avg_max is not None:
                                        st.markdown(f"**{period} range**")
                                        st.write(f"{selected_currency} {avg_min:,.0f}–{avg_max:,.0f} · based on {group.get('count', 0)} listings")
                                        st.caption(
                                            f"Typical midpoint: {selected_currency} {group.get('median_midpoint', 0):,.0f}; "
                                            f"middle half: {selected_currency} {group.get('q1_midpoint', 0):,.0f}–{group.get('q3_midpoint', 0):,.0f}."
                                        )
                                period_sample_count = sum(int(group.get("count", 0)) for group in period_groups)
                                unknown_period_count = max(salary_count - period_sample_count, 0)
                                if unknown_period_count:
                                    st.caption(f"Pay period was unclear for {unknown_period_count} listings; see the separate rough estimate below.")
                                if rough_salary:
                                    st.markdown("**Approximate reported amount · period unclear**")
                                    st.write(
                                        f"{selected_currency} {rough_salary['average_min']:,.0f}–"
                                        f"{rough_salary['average_max']:,.0f} · based on {rough_salary['count']} listings"
                                    )
                                    st.caption(
                                        f"Average midpoint: {selected_currency} {rough_salary['average_midpoint']:,.0f}; "
                                        f"median midpoint: {selected_currency} {rough_salary['median_midpoint']:,.0f}; "
                                        f"middle 50%: {selected_currency} {rough_salary['q1_midpoint']:,.0f}–"
                                        f"{rough_salary['q3_midpoint']:,.0f}. "
                                        "This is only a rough signal; the source does not say whether pay is hourly, monthly, or annual."
                                    )
                            elif salary_count or rough_salary:
                                if rough_salary:
                                    st.markdown("**Approximate reported amount · period unclear**")
                                    st.write(
                                        f"{selected_currency} {rough_salary['average_min']:,.0f}–"
                                        f"{rough_salary['average_max']:,.0f} · based on {rough_salary['count']} listings"
                                    )
                                    st.metric("Average midpoint", f"{selected_currency} {rough_salary['average_midpoint']:,.0f}")
                                    st.caption(
                                        f"Median midpoint: {selected_currency} {rough_salary['median_midpoint']:,.0f}; "
                                        f"middle 50%: {selected_currency} {rough_salary['q1_midpoint']:,.0f}–"
                                        f"{rough_salary['q3_midpoint']:,.0f}. "
                                        "Rough listing signal only. Pay periods may differ (hourly, monthly, or annual), "
                                        "so this is not a comparable salary band."
                                    )
                                else:
                                    st.caption("Salary values were reported, but no usable amounts could be converted.")
                            else:
                                st.caption("The retrieved postings did not contain enough disclosed salary information for a band.")
                            evidence = salary_insight.evidence if salary_insight else ""
                            method = "Converted listing values are grouped by stated pay period. Values without a stated period are shown separately as an approximate average and may not be comparable."
                        else:
                            skills = analysis.get("skills", [])[:5]
                            max_skill_count = max((int(row[1]) for row in skills), default=0)
                            if skills:
                                for skill, count in skills:
                                    st.progress(
                                        int(count) / max_skill_count if max_skill_count else 0,
                                        text=f"{skill.title()} · {int(count):,} postings",
                                    )
                                st.caption("Each skill counts at most once per posting; common spelling variants are combined.")
                            else:
                                st.caption("No skills could be counted reliably in the available postings.")
                            evidence = skills_insight.evidence if skills_insight else ""
                            method = "Normalized keyword matching across posting titles and descriptions."
                        with st.expander("Evidence and how this is calculated"):
                            st.caption(method)
                            if evidence:
                                st.write(evidence)
                            else:
                                st.caption("No additional source excerpt was selected for this dimension.")

            st.write("")
            with st.container(border=True):
                outlook_col, reason_col = st.columns([1, 3])
                with outlook_col:
                    st.markdown('<div class="insight-kicker">Hiring outlook</div>', unsafe_allow_html=True)
                    st.subheader(brief.hiring_outlook)
                with reason_col:
                    st.write(brief.outlook_reason)
                    st.caption("This is a demand-side signal from job listings; the feed does not measure available candidate supply.")

            with st.expander("Run notes and assumptions"):
                for note in brief.run_notes:
                    st.markdown(f"- {note}")
            with st.expander("Full written brief"):
                st.markdown(result.get("markdown", ""))
            st.download_button(
                "Download readable brief (.md)",
                result.get("markdown", ""),
                file_name="talent-market-brief.md",
                mime="text/markdown",
            )
    with signals_tab:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Top hiring employers")
            employers = analysis.get("employers", [])
            if employers:
                st.dataframe(
                    {"Employer": [row[0] for row in employers], "Postings": [row[1] for row in employers]},
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("No employer counts available for this run.")
        with right:
            st.markdown("#### Most-mentioned skills")
            skills = analysis.get("skills", [])
            if skills:
                st.dataframe(
                    {"Skill": [row[0] for row in skills], "Postings": [row[1] for row in skills]},
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("No skills could be counted reliably in the available postings.")
        st.markdown("#### Compensation snapshot")
        st.info(brief.recommendations.salary_band)
        st.caption("Currency values use reference rates when needed. Pay periods are inferred only when explicitly stated in listing text; unknown periods are excluded from numeric bands.")
    with json_tab:
        raw = json.dumps(brief.model_dump(), indent=2, ensure_ascii=False)
        st.download_button("Download brief as JSON", raw, file_name="talent-market-brief.json", mime="application/json")
        st.json(brief.model_dump())
    with details_tab:
        st.markdown("#### Run configuration and diagnostics")
        st.json({
            "search_plan": result.get("search_plan"),
            "target_postings": target,
            "search_expansions": result.get("retry_count", 0),
            "analysis_metrics": analysis,
            "errors": result.get("error_notes", []),
            "brief_run_notes": brief.run_notes,
        })
        st.caption("For a successful 200+ Gemini batch run, verify that `gemini_batches_succeeded` equals the chunk count and `gemini_batch_errors` is empty.")
else:
    st.markdown(
        '<div class="tiny-note">Start a search to see posting volume, salary signals, skill demand, and a structured market brief.</div>',
        unsafe_allow_html=True,
    )
