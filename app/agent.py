from __future__ import annotations

import json, os, re, statistics, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()


class Posting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    description: str = ""
    url: str = ""
    created: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = ""
    salary_period: str = "unspecified"
    salary_is_predicted: bool = False


class SearchPlan(BaseModel):
    titles: list[str]
    location: str
    country: str
    results_per_page: int = 50
    page: int = 1
    radius_km: int = 25
    sort_by: str = "date"
    date_range: str = "All available listings"
    date_range_days: int = 0


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int = Field(ge=0)
    evidence: str = ""


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: list[str]
    postings_analyzed: int
    generated_at: str


class BatchEvidence(BaseModel):
    posting_id: str
    field: Literal["title", "company", "location", "created", "description", "salary_evidence"]
    quote: str


class BatchAnalysis(BaseModel):
    demand_summary: str = Field(default="", max_length=500)
    compensation_summary: str = Field(default="", max_length=500)
    skills_summary: str = Field(default="", max_length=500)
    demand_evidence: list[BatchEvidence] = Field(default_factory=list)
    compensation_evidence: list[BatchEvidence] = Field(default_factory=list)
    skill_evidence: list[BatchEvidence] = Field(default_factory=list)


def _salary_evidence(job: dict[str, Any]) -> str:
    return json.dumps({
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        "salary_currency": job.get("salary_currency", ""),
        "salary_period": job.get("salary_period", "unspecified"),
        "salary_is_predicted": bool(job.get("salary_is_predicted", False)),
    }, ensure_ascii=False, sort_keys=True)


def _format_salary_evidence(job: dict[str, Any], target_currency: str) -> str:
    low, high = job.get("salary_min"), job.get("salary_max")
    if low is None and high is None:
        return "No numeric salary range was supplied"
    low = float(low if low is not None else high)
    high = float(high if high is not None else low)
    currency = str(job.get("salary_currency") or "currency not identified").upper()
    period = str(job.get("salary_period") or "unspecified")
    if period == "unspecified":
        period = "not stated"
    status = "Adzuna estimate" if job.get("salary_is_predicted") else "non-predicted listing value"
    original = f"{currency} {low:,.0f}–{high:,.0f}"
    converted = ""
    if currency != "currency not identified":
        try:
            rate, _ = _exchange_rate(currency, target_currency)
            converted_low, converted_high = low * rate, high * rate
            converted = f"; approximately {target_currency} {converted_low:,.0f}–{converted_high:,.0f}"
        except (requests.RequestException, KeyError, ValueError, TypeError):
            converted = f"; conversion to {target_currency} unavailable"
    return f"Original listing: {original}{converted}; pay period: {period}; {status}"


def _matches_role(job: dict[str, Any], role: str) -> bool:
    """Reject evidence from broad-search listings that do not mention the requested specialty."""
    role_terms = re.findall(r"[a-z0-9+#.]+", role.casefold())
    generic_titles = {
        "developer", "engineer", "analyst", "manager", "specialist", "associate",
        "consultant", "professional", "jobs", "job", "senior", "junior", "mid", "level",
    }
    distinctive = [term for term in role_terms if term not in generic_titles]
    terms = distinctive or role_terms
    if not terms:
        return True
    text = f"{job.get('title', '')} {job.get('description', '')}".casefold()
    for term in terms:
        if re.fullmatch(r"[a-z0-9]+", term):
            if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text):
                return True
        elif term in text:
            return True
    return False


def _batch_compensation_note(batch_index: int, jobs: list[dict[str, Any]]) -> str:
    """Summarize salary disclosure and period coverage from the raw records."""
    salary_jobs = [
        job for job in jobs
        if job.get("salary_min") is not None or job.get("salary_max") is not None
    ]
    if not salary_jobs:
        return f"Batch {batch_index + 1}: no numeric salary values were supplied."
    period_counts: Counter[str] = Counter()
    disclosed_count = 0
    estimate_count = 0
    for job in salary_jobs:
        period = str(job.get("salary_period") or _infer_salary_period(job.get("description", "")))
        period_counts[period] += 1
        if job.get("salary_is_predicted"):
            estimate_count += 1
        else:
            disclosed_count += 1
    period_labels = [
        f"{count} {period if period != 'unspecified' else 'period not stated'}"
        for period, count in sorted(period_counts.items())
    ]
    sources = []
    if disclosed_count:
        sources.append(f"{disclosed_count} disclosed range(s)")
    if estimate_count:
        sources.append(f"{estimate_count} Adzuna estimate(s)")
    return (
        f"Batch {batch_index + 1}: " + " and ".join(sources)
        + "; stated pay periods: " + ", ".join(period_labels) + "."
    )


def _verify_batch_evidence(
    analysis: BatchAnalysis, jobs: list[dict[str, Any]], target_currency: str, role: str
) -> dict[str, list[dict[str, str]]]:
    """Keep excerpts that match both the source posting and the requested role specialty."""
    by_id = {str(job.get("id", "")): job for job in jobs if str(job.get("id", ""))}
    fields = {
        "demand": analysis.demand_evidence,
        "compensation": analysis.compensation_evidence,
        "skills": analysis.skill_evidence,
    }
    allowed_fields = {
        "demand": {"title", "company", "location", "created", "description"},
        "compensation": {"description", "salary_evidence"},
        "skills": {"title", "description"},
    }
    verified: dict[str, list[dict[str, str]]] = {name: [] for name in fields}
    for dimension, selections in fields.items():
        seen: set[tuple[str, str, str]] = set()
        for selection in selections:
            job = by_id.get(selection.posting_id)
            quote = re.sub(r"\s+", " ", selection.quote).strip()
            if not job or selection.field not in allowed_fields[dimension] or not quote or len(quote) > 160:
                continue
            if not _matches_role(job, role):
                continue
            source_value = {
                "title": job.get("title", ""),
                "company": job.get("company", ""),
                "location": job.get("location", ""),
                "created": job.get("created", ""),
                "description": job.get("description", ""),
                "salary_evidence": _salary_evidence(job),
            }[selection.field]
            source_text = re.sub(r"\s+", " ", str(source_value or "")).strip()
            if quote.casefold() not in source_text.casefold():
                continue
            if selection.field == "salary_evidence":
                if job.get("salary_min") is None and job.get("salary_max") is None:
                    continue
                quote = _format_salary_evidence(job, target_currency)
            key = (selection.posting_id, selection.field, quote.casefold())
            if key in seen:
                continue
            seen.add(key)
            verified[dimension].append({
                "posting_id": selection.posting_id,
                "field": selection.field,
                "quote": quote,
            })
            if len(verified[dimension]) >= 1:
                break
    return verified


class ScoutState(TypedDict, total=False):
    role: str
    location: str
    seniority: str
    work_mode: str
    currency: str
    request_details: str
    clarifications: list[dict[str, str]]
    clarification_history: list[dict[str, Any]]
    clarification_round: int
    answers: str
    is_clear: bool
    search_plan: dict[str, Any]
    planned_calls: list[dict[str, Any]]
    postings: list[dict[str, Any]]
    excluded_posting_ids: list[str]
    retry_count: int
    target_postings: int
    date_range_days: int
    planning_seconds: float
    search_seconds: float
    analysis_seconds: float
    error_notes: list[str]
    analysis: dict[str, Any]
    brief: dict[str, Any]
    markdown: str


def _secret(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def _infer_salary_period(description: str) -> str:
    """Infer a pay period only when the listing text states it explicitly."""
    text = re.sub(r"\s+", " ", str(description or "").lower())
    patterns = (
        ("annual", r"\b(?:per\s+(?:year|annum)|annually|annual\s+(?:salary|pay|compensation)|(?:salary|pay)\s+(?:is\s+)?annual|p\.?\s*a\.?|pa)\b"),
        ("monthly", r"\b(?:per\s+month|monthly|/\s*month|monthly\s+(?:salary|pay))\b"),
        ("weekly", r"\b(?:per\s+week|weekly|/\s*week|weekly\s+(?:salary|pay))\b"),
        ("daily", r"\b(?:per\s+day|daily|/\s*day|daily\s+(?:rate|pay))\b"),
        ("hourly", r"\b(?:per\s+hour|hourly|/\s*(?:hour|hr)|per\s+hr|hourly\s+(?:rate|pay))\b"),
    )
    found = [period for period, pattern in patterns if re.search(pattern, text)]
    return found[0] if len(found) == 1 else "unspecified"


_FX_CACHE: dict[tuple[str, str], tuple[float, float, str]] = {}


def _exchange_rate(source: str, target: str) -> tuple[float, str]:
    """Return a cached Frankfurter reference rate and its observation date."""
    source, target = source.upper(), target.upper()
    if source == target:
        return 1.0, "same currency"
    key = (source, target)
    cached = _FX_CACHE.get(key)
    now = time.time()
    if cached and now - cached[0] < 8 * 60 * 60:
        return cached[1], cached[2]
    response = requests.get(
        "https://api.frankfurter.dev/v1/latest",
        params={"base": source, "symbols": target},
        timeout=4,
    )
    response.raise_for_status()
    body = response.json()
    rate = float(body["rates"][target])
    observed = str(body.get("date", "unknown date"))
    _FX_CACHE[key] = (now, rate, observed)
    return rate, observed


def _llm() -> ChatGoogleGenerativeAI | None:
    key = _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")
    if not key:
        return None
    return ChatGoogleGenerativeAI(
        model=_secret("GEMINI_MODEL", "gemini-3.8-flash"),
        google_api_key=key,
        temperature=0,
        # Avoid LangChain's default multi-minute retry behavior in an interactive demo.
        timeout=20,
        max_retries=1,
    )


def _country(location: str) -> str:
    s = location.lower()
    mapping = {
        "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "new delhi": "in", "hyderabad": "in", "pune": "in", "chennai": "in",
        "kolkata": "in", "calcutta": "in", "ahmedabad": "in", "jaipur": "in", "lucknow": "in", "kanpur": "in", "nagpur": "in", "indore": "in", "bhopal": "in", "patna": "in", "surat": "in", "vadodara": "in", "coimbatore": "in", "kochi": "in", "thiruvananthapuram": "in", "chandigarh": "in", "guwahati": "in", "visakhapatnam": "in", "noida": "in", "gurgaon": "in", "gurugram": "in", "faridabad": "in", "agra": "in", "varanasi": "in", "bhubaneswar": "in", "rajkot": "in", "ludhiana": "in",
        "united states": "us", "usa": "us", "texas": "us", "new york": "us", "san francisco": "us",
        "united kingdom": "gb", "london": "gb", "manchester": "gb", "canada": "ca", "australia": "au",
        "germany": "de", "berlin": "de", "munich": "de", "münchen": "de", "hamburg": "de", "frankfurt": "de", "cologne": "de", "köln": "de", "stuttgart": "de",
        "france": "fr", "paris": "fr", "netherlands": "nl", "amsterdam": "nl", "ireland": "ie", "dublin": "ie", "spain": "es", "madrid": "es", "italy": "it", "rome": "it",
    }
    for key, val in mapping.items():
        if key in s:
            return val
    return "us"


def _safe_adzuna_error(exc: BaseException) -> str:
    """Describe Adzuna failures without exposing request URLs or query parameters."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if status:
            return f"HTTP {int(status)} from Adzuna"
        current = current.__cause__ or current.__context__
    if isinstance(exc, requests.Timeout):
        return "request timed out"
    if isinstance(exc, requests.ConnectionError):
        return "connection failed"
    return f"request failed ({type(exc).__name__})"


@tool
def search_jobs(query: str, location: str, country: str = "us", page: int = 1, results_per_page: int = 50, radius_km: int = 25) -> list[dict[str, Any]]:
    """Search current job advertisements using Adzuna. Returns title, employer, location, description, URL, date and available salary fields."""
    app_id, app_key = _secret("ADZUNA_APP_ID"), _secret("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        raise ValueError("Add ADZUNA_APP_ID and ADZUNA_APP_KEY to .env or Streamlit secrets.")
    country = country.lower().strip()
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{max(1, page)}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "distance": min(max(radius_km, 1), 100),
        "results_per_page": min(max(results_per_page, 1), 50),
        "sort_by": "date",
        "content-type": "application/json",
    }
    currency_by_country = {"in": "INR", "us": "USD", "gb": "GBP", "de": "EUR", "fr": "EUR", "nl": "EUR", "ie": "EUR", "es": "EUR", "it": "EUR", "ca": "CAD", "au": "AUD"}
    # Keep failure handling bounded so a slow/throttled free API doesn't stall a demo.
    for attempt in range(2):
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    time.sleep(0.5)
                response.raise_for_status()
            response.raise_for_status()
            data = response.json()
            postings = []
            for job in data.get("results", []):
                lo, hi = job.get("salary_min"), job.get("salary_max")
                predicted = str(job.get("salary_is_predicted", "0")).strip().lower() in {"1", "true", "yes"}
                description = re.sub(r"<[^>]+>", " ", job.get("description", ""))
                postings.append(Posting(
                    id=str(job.get("id", "")),
                    title=job.get("title", ""),
                    company=job.get("company", {}).get("display_name", "Unknown"),
                    location=job.get("location", {}).get("display_name", location),
                    description=description,
                    url=job.get("redirect_url", ""),
                    created=job.get("created", ""),
                    salary_min=lo,
                    salary_max=hi,
                    salary_currency=currency_by_country.get(country, ""),
                    salary_period=_infer_salary_period(description),
                    salary_is_predicted=predicted,
                ).model_dump())
            return postings
        except requests.RequestException as exc:
            if attempt == 1:
                raise RuntimeError(f"Adzuna request failed after 2 attempts ({_safe_adzuna_error(exc)}).") from None
    return []



def _clarity(state: ScoutState) -> dict[str, Any]:
    role, location = state.get("role", "").strip(), state.get("location", "").strip()
    unclear_role = len(role) < 3 or role.lower() in {"engineer", "developer", "analyst", "manager", "designer", "nurse"}
    unclear_location = not location or location.lower() in {"texas", "california", "india", "usa", "united states", "canada"}
    questions = []
    if unclear_role:
        questions.append({"field": "role", "question": f"What kind of {role or 'role'} do you mean? (e.g. software, civil, or mechanical engineer)"})
    if unclear_location:
        questions.append({"field": "location", "question": f"Which city or metro area in {location or 'your preferred region'} should I search?"})
    updates: dict[str, Any] = {"is_clear": not questions, "clarifications": questions[:3]}
    if questions and state.get("clarification_round", 0) >= 2:
        errors = list(state.get("error_notes", []))
        errors.append("The request remained vague after two clarification turns; proceeding with the latest answers and noting the limitation.")
        updates["error_notes"] = errors
    return updates


def _clarify(state: ScoutState) -> dict[str, Any]:
    questions = state.get("clarifications", [])
    answers = interrupt({"type": "clarification", "questions": questions})
    if isinstance(answers, dict):
        mapped = {str(key): str(value).strip() for key, value in answers.items() if str(value).strip()}
    else:
        # Backward-compatible parsing for an older UI that resumed with a semicolon string.
        parts = [part.strip() for part in str(answers).split(";", max(0, len(questions) - 1))]
        mapped = {q.get("field", "role"): parts[i] for i, q in enumerate(questions) if i < len(parts) and parts[i]}
    updates: dict[str, Any] = {
        "answers": "; ".join(f"{field}: {value}" for field, value in mapped.items()),
        "clarification_history": list(state.get("clarification_history", [])) + [{"questions": questions, "answers": mapped}],
        "clarification_round": int(state.get("clarification_round", 0)) + 1,
    }
    for field in ("role", "location", "seniority", "work_mode", "currency"):
        if mapped.get(field):
            updates[field] = mapped[field]
    return updates


def _route_clarity(state: ScoutState) -> str:
    if state.get("is_clear"):
        return "plan"
    if state.get("clarification_round", 0) >= 2:
        return "plan"
    return "clarify"


def _plan(state: ScoutState) -> dict[str, Any]:
    started = time.monotonic()
    role = state.get("role", "").strip()
    date_days = int(state.get("date_range_days", 0))
    date_label = f"Past {date_days} days" if date_days else "All available listings"
    plan = SearchPlan(titles=[role, role + " jobs"] if role else [], location=state.get("location", ""), country=_country(state.get("location", "")), results_per_page=50, radius_km=25, date_range=date_label, date_range_days=date_days)
    planned_calls: list[dict[str, Any]] = []
    errors: list[str] = []
    llm = _llm()
    if llm:
        try:
            # Gemini selects query arguments using the registered LangChain tool schema.
            response = llm.bind_tools([search_jobs]).invoke([
                SystemMessage(content="Plan a focused Adzuna job search. Use search_jobs tool calls to propose up to three distinct, relevant title queries. Keep the requested geography and seniority. Do not answer in prose."),
                HumanMessage(content=f"Role: {role}; location: {plan.location}; Adzuna country: {plan.country}; seniority: {state.get('seniority', '')}; work mode: {state.get('work_mode', '')}. Return up to three tool calls with useful title variants."),
            ])
            for call in getattr(response, "tool_calls", []):
                if call.get("name") != "search_jobs":
                    continue
                args = call.get("args", {})
                query = str(args.get("query", "")).strip()
                if query:
                    planned_calls.append({"query": query, "location": plan.location, "country": plan.country})
            planned_calls = list({call["query"].lower(): call for call in planned_calls}.values())[:3]
            if planned_calls:
                plan.titles = [call["query"] for call in planned_calls]
        except Exception as exc:
            error_name = type(exc).__name__
            if "rate" in error_name.lower() or "429" in str(exc):
                errors.append("Gemini search planning hit an API rate limit; direct role queries were used instead. Check the Gemini model quota and retry after it resets.")
            else:
                errors.append(f"Gemini search planning failed; direct role queries were used instead ({error_name}).")
    if not planned_calls:
        planned_calls = [{"query": title, "location": plan.location, "country": plan.country} for title in plan.titles[:3]]
    return {"search_plan": plan.model_dump(), "planned_calls": planned_calls, "target_postings": int(state.get("target_postings", 100)), "retry_count": 0, "error_notes": errors, "planning_seconds": round(time.monotonic() - started, 2)}



def _fetch(state: ScoutState) -> dict[str, Any]:
    started = time.monotonic()
    plan = SearchPlan(**state["search_plan"])
    all_jobs = list(state.get("postings", []))
    errors = [
        note for note in state.get("error_notes", [])
        if not (note.startswith("Excluded ") and "outside the selected date range" in note)
    ]
    excluded_ids = list(state.get("excluded_posting_ids", []))
    excluded_id_set = set(excluded_ids)
    queries = state.get("planned_calls") or [{"query": title} for title in plan.titles[:3]]
    calls = [{
        "query": str(item.get("query") or plan.titles[0]),
        "location": plan.location,
        "country": plan.country,
        "page": int(item.get("page", 1 + state.get("retry_count", 0))),
        "results_per_page": 50,
        "radius_km": plan.radius_km,
    } for item in queries[:3]]
    # These are the validated tool calls Gemini planned; retries reuse them with a wider page/radius.
    with ThreadPoolExecutor(max_workers=max(1, len(calls))) as pool:
        futures = {pool.submit(search_jobs.invoke, call): call for call in calls}
        for future in as_completed(futures):
            call = futures[future]
            try:
                all_jobs.extend(future.result())
            except Exception as exc:
                errors.append(f"Search for '{call['query']}' failed: {_safe_adzuna_error(exc)}.")
    unique = {}
    for job in all_jobs:
        key = str(job.get("id") or job.get("url") or (job.get("title"), job.get("company"), job.get("location"))).lower()
        unique[key] = job
    if plan.date_range_days:
        cutoff = datetime.now(timezone.utc) - timedelta(days=plan.date_range_days)
        in_range: dict[str, dict[str, Any]] = {}
        for key, job in unique.items():
            try:
                created = datetime.fromisoformat(str(job.get("created", "")).replace("Z", "+00:00"))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                if created >= cutoff:
                    in_range[key] = job
                else:
                    if key not in excluded_id_set:
                        excluded_ids.append(key)
                        excluded_id_set.add(key)
            except (ValueError, TypeError):
                if key not in excluded_id_set:
                    excluded_ids.append(key)
                    excluded_id_set.add(key)
        unique = in_range
        if excluded_ids:
            errors.append(f"Excluded {len(excluded_ids)} unique postings outside the selected date range or with invalid dates.")
    elapsed = time.monotonic() - started
    return {"postings": list(unique.values())[:500], "error_notes": errors,
            "excluded_posting_ids": excluded_ids,
            "search_seconds": round(float(state.get("search_seconds", 0)) + elapsed, 2)}



def _enough(state: ScoutState) -> str:
    return "analyze" if len(state.get("postings", [])) >= state.get("target_postings", 100) or state.get("retry_count", 0) >= 2 else "broaden"


def _broaden(state: ScoutState) -> dict[str, Any]:
    plan = SearchPlan(**state["search_plan"])
    expansion = int(state.get("retry_count", 0)) + 1
    plan.radius_km = min(plan.radius_km * 2, 100)
    role = re.sub(r"\b(entry[- ]level|junior|mid[- ]level|senior|lead|principal|staff)\b", "", state.get("role", ""), flags=re.I)
    role = re.sub(r"\s+", " ", role).strip()
    words = role.lower().split()
    tech = next((word for word in words if word in {"java", "python", "javascript", "typescript", "react", "c++", "c#", ".net", "golang", "ruby", "php", "scala", "kotlin"}), "")
    if tech:
        candidates = [f"{tech} software engineer", f"{tech} programmer", f"{tech} backend developer", f"{tech} application developer"]
    elif "data" in words and ("analyst" in words or "scientist" in words):
        candidates = (["data analyst", "business intelligence analyst", "reporting analyst", "data analytics"]
                      if "analyst" in words else ["data scientist", "applied scientist", "machine learning scientist", "machine learning engineer"])
    elif any(word in words for word in ("developer", "engineer")):
        candidates = [role, "software developer", "software engineer", "application developer"]
    elif "analyst" in words:
        candidates = [role, "business analyst", "reporting analyst", "operations analyst"]
    else:
        candidates = [role, f"{role} jobs", f"{role} specialist", f"{role} professional"]

    existing = state.get("planned_calls") or [{"query": title} for title in plan.titles]
    exact_query = str(existing[0].get("query", role)) if existing else role
    # Each of the two permitted expansions mixes a next exact-results page with
    # fresh, broader titles on page 1, rather than repeating the same query set.
    chosen = [{"query": exact_query, "page": expansion + 1}]
    already = {str(item.get("query", "")).strip().lower() for item in existing}
    for query in candidates:
        key = query.strip().lower()
        if key and key not in already and key not in {item["query"].lower() for item in chosen}:
            chosen.append({"query": query, "page": 1})
        if len(chosen) == 3:
            break
    plan.titles = [item["query"] for item in chosen]
    plan.page = expansion + 1
    return {"search_plan": plan.model_dump(), "planned_calls": chosen, "retry_count": expansion}



def _analyze(state: ScoutState) -> dict[str, Any]:
    started = time.monotonic()
    jobs = state.get("postings", [])
    # Cap prompt size; 200+ records are analyzed in bounded chunks.
    chunks = [jobs[i:i+200] for i in range(0, len(jobs), 200)] or [[]]
    normalized = Counter()
    employer_counts = Counter()
    disclosed_ranges: list[tuple[float, float, str, str]] = []
    predicted_ranges: list[tuple[float, float, str, str]] = []
    recent = 0
    now = datetime.now(timezone.utc)
    skill_aliases = {
        "python": ("python",), "sql": ("sql",), "excel": ("excel", "ms excel", "microsoft excel"),
        "power bi": ("power bi", "powerbi"), "tableau": ("tableau",),
        "aws": ("aws", "amazon web services"), "azure": ("azure", "microsoft azure"),
        "javascript": ("javascript", "js"), "react": ("react", "react.js", "reactjs"),
        "java": ("java",), "salesforce": ("salesforce",),
        "communication": ("communication",),
        "project management": ("project management", "project-management"),
        "machine learning": ("machine learning", "ml"),
        "data analysis": ("data analysis", "data analytics"),
        "postgresql": ("postgresql", "postgres", "postgre sql"),
        "docker": ("docker",), "kubernetes": ("kubernetes", "k8s"),
        "c++": ("c++",), "c#": ("c#",), "typescript": ("typescript", "ts"),
        "git": ("git",), "linux": ("linux",),
    }
    for job in jobs:
        employer_counts[job.get("company") or "Unknown"] += 1
        text = (job.get("title", "") + " " + job.get("description", "")).lower()
        for skill, aliases in skill_aliases.items():
            # A canonical skill contributes at most once per posting, including spelling variants.
            if any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text) for alias in aliases):
                normalized[skill] += 1
        try:
            if datetime.fromisoformat(job.get("created", "").replace("Z", "+00:00")) >= now - timedelta(days=30): recent += 1
        except (ValueError, TypeError): pass
        lo, hi = job.get("salary_min"), job.get("salary_max")
        if lo is not None or hi is not None:
            low = float(lo if lo is not None else hi)
            high = float(hi if hi is not None else lo)
            if low > 0 and high > 0:
                source_currency = str(job.get("salary_currency") or "").upper()
                is_predicted = bool(job.get("salary_is_predicted", False))
                period = str(job.get("salary_period") or _infer_salary_period(job.get("description", "")))
                (predicted_ranges if is_predicted else disclosed_ranges).append((low, high, source_currency, period))
    pay_share = round(len(disclosed_ranges) / max(len(jobs), 1) * 100)
    target_currency = str(state.get("currency") or "INR").upper()
    selected_ranges = disclosed_ranges or predicted_ranges
    converted_ranges: list[tuple[float, float, str]] = []
    fx_dates: list[str] = []
    fx_errors: list[str] = []
    for low, high, source_currency, period in selected_ranges:
        if not source_currency:
            fx_errors.append("unknown source currency")
            continue
        try:
            rate, rate_date = _exchange_rate(source_currency, target_currency)
            converted_ranges.append((low * rate, high * rate, period))
            if rate_date != "same currency":
                fx_dates.append(rate_date)
        except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
            fx_errors.append(f"{source_currency}→{target_currency} ({type(exc).__name__})")
    period_groups: dict[str, list[tuple[float, float]]] = {}
    for low, high, period in converted_ranges:
        if period != "unspecified":
            period_groups.setdefault(period, []).append((low, high))
    salary_stats: list[dict[str, Any]] = []
    for period, ranges in sorted(period_groups.items(), key=lambda item: (-len(item[1]), item[0])):
        midpoints = sorted((low + high) / 2 for low, high in ranges)
        median_midpoint = statistics.median(midpoints)
        lower_half = midpoints[:len(midpoints) // 2]
        upper_half = midpoints[(len(midpoints) + 1) // 2:]
        salary_stats.append({
            "period": period,
            "count": len(ranges),
            "average_min": statistics.mean(low for low, _ in ranges),
            "average_max": statistics.mean(high for _, high in ranges),
            "median_midpoint": median_midpoint,
            "q1_midpoint": statistics.median(lower_half) if lower_half else median_midpoint,
            "q3_midpoint": statistics.median(upper_half) if upper_half else median_midpoint,
        })
    # Legacy scalar fields represent the most common explicitly identified period only.
    primary_stats = salary_stats[0] if salary_stats else {}
    band_source = "disclosed listings" if disclosed_ranges else "Adzuna salary estimates"
    unspecified_ranges = [(low, high) for low, high, item_period in converted_ranges if item_period == "unspecified"]
    approx_unknown_period_salary = None
    if unspecified_ranges:
        unknown_midpoints = sorted((low + high) / 2 for low, high in unspecified_ranges)
        unknown_lower_half = unknown_midpoints[:len(unknown_midpoints) // 2]
        unknown_upper_half = unknown_midpoints[(len(unknown_midpoints) + 1) // 2:]
        unknown_median = statistics.median(unknown_midpoints)
        approx_unknown_period_salary = {
            "count": len(unspecified_ranges),
            "average_min": statistics.mean(low for low, _ in unspecified_ranges),
            "average_max": statistics.mean(high for _, high in unspecified_ranges),
            "average_midpoint": statistics.mean((low + high) / 2 for low, high in unspecified_ranges),
            "median_midpoint": unknown_median,
            "q1_midpoint": statistics.median(unknown_lower_half) if unknown_lower_half else unknown_median,
            "q3_midpoint": statistics.median(unknown_upper_half) if unknown_upper_half else unknown_median,
            "source": band_source,
        }
    avg_min = primary_stats.get("average_min")
    avg_max = primary_stats.get("average_max")
    median_midpoint = primary_stats.get("median_midpoint")
    q1 = primary_stats.get("q1_midpoint")
    q3 = primary_stats.get("q3_midpoint")
    salary_band = "Insufficient disclosed salary data to recommend a numeric band"
    if selected_ranges and not converted_ranges and fx_errors:
        salary_band = f"Salary values were found, but none could be converted to {target_currency}."
    if salary_stats:
        period_bands = [
            f"{stat['period']}: average {target_currency} {stat['average_min']:,.0f}–{stat['average_max']:,.0f} "
            f"(n={stat['count']}; median midpoint {target_currency} {stat['median_midpoint']:,.0f}; "
            f"middle 50% {target_currency} {stat['q1_midpoint']:,.0f}–{stat['q3_midpoint']:,.0f})"
            for stat in salary_stats
        ]
        salary_band = f"Salary data from {band_source}, grouped by explicitly stated pay period: " + "; ".join(period_bands)
        unspecified_count = sum(1 for _, _, period in converted_ranges if period == "unspecified")
        if unspecified_count:
            rough = approx_unknown_period_salary
            salary_band += (
                f". Separately, listings with unspecified pay period show an approximate average range of "
                f"{target_currency} {rough['average_min']:,.0f}–{rough['average_max']:,.0f} "
                f"(average midpoint {target_currency} {rough['average_midpoint']:,.0f}; n={unspecified_count}); "
                f"median midpoint {target_currency} {rough['median_midpoint']:,.0f}, middle 50% "
                f"{target_currency} {rough['q1_midpoint']:,.0f}–{rough['q3_midpoint']:,.0f}; "
                "pay period is unknown, so these are approximate listing amounts and may mix hourly, monthly, and annual values."
            )
        if fx_dates:
            salary_band += f"; reference rates dated {max(fx_dates)}"
        if fx_errors:
            salary_band += f"; {len(fx_errors)} listing(s) excluded because conversion data was unavailable"
    elif converted_ranges:
        rough = approx_unknown_period_salary
        salary_band = (
            f"Approximate reported amount (pay period unspecified): average range {target_currency} "
            f"{rough['average_min']:,.0f}–{rough['average_max']:,.0f} across {rough['count']} {band_source}; "
            f"average midpoint {target_currency} {rough['average_midpoint']:,.0f}; median midpoint "
            f"{target_currency} {rough['median_midpoint']:,.0f}; middle 50% "
            f"{target_currency} {rough['q1_midpoint']:,.0f}–{rough['q3_midpoint']:,.0f}. This is a rough listing signal only: "
            "the listings do not state whether amounts are hourly, monthly, or annual, so they may not be comparable."
        )
    period = salary_stats[0]["period"] if len(salary_stats) == 1 else ("multiple, reported separately" if salary_stats else "unspecified")
    currency = target_currency
    top_employer_count = employer_counts.most_common(1)[0][1] if employer_counts else 0
    top_employer_share_pct = round(top_employer_count / max(len(jobs), 1) * 100)
    recent_pct = round(recent / max(len(jobs), 1) * 100)
    if len(jobs) < 10:
        hiring_outlook = "Hard to fill"
        outlook_reason = f"Only {len(jobs)} postings were found; this thin API sample cannot establish that the role is truly scarce."
    elif len(jobs) >= 100 and len(employer_counts) >= 20 and recent_pct >= 25:
        hiring_outlook = "Favourable"
        outlook_reason = f"{len(jobs)} postings across {len(employer_counts)} employers, with {recent_pct}% dated within 30 days, show strong demand-side volume; candidate supply is not measured."
    else:
        hiring_outlook = "Competitive"
        outlook_reason = f"{len(jobs)} postings across {len(employer_counts)} employers indicate active demand; the feed does not measure candidate supply."
    data = {
        "count": len(jobs), "recent_30d": recent, "employers": employer_counts.most_common(5),
        "skills": normalized.most_common(10), "salary_count": len(disclosed_ranges),
        "predicted_salary_count": len(predicted_ranges), "pay_share_pct": pay_share,
        "average_salary_min": avg_min, "average_salary_max": avg_max, "median_salary_midpoint": median_midpoint,
        "salary_q1_midpoint": q1, "salary_q3_midpoint": q3, "salary_band": salary_band,
        "salary_period_groups": salary_stats,
        "approx_unknown_period_salary": approx_unknown_period_salary,
        "currency": currency, "period": period, "chunks": len(chunks),
        "unique_employers": len(employer_counts), "top_employer_share_pct": top_employer_share_pct,
        "recent_pct": recent_pct, "hiring_outlook": hiring_outlook, "outlook_reason": outlook_reason,
        "compensation_batch_notes": [_batch_compensation_note(index, chunk) for index, chunk in enumerate(chunks)],
    }
    llm = _llm()
    if llm and jobs:
        batch_errors: list[str] = []
        def analyze_batch(batch_index: int, batch_jobs: list[dict[str, Any]]) -> BatchAnalysis:
            compact = [{
                "id": str(job.get("id", "")),
                "title": job.get("title", ""),
                "company": job.get("company", ""),
                "location": job.get("location", ""),
                "created": job.get("created", ""),
                "salary_evidence": _salary_evidence(job),
                "description": str(job.get("description", ""))[:350],
            } for job in batch_jobs]
            prompt = (
                "Analyze this batch across demand, compensation, and skills. Return a concise, qualitative synthesis "
                "for each dimension in its matching summary field, based only on these postings. Do not invent counts, "
                "salary amounts, currency conversions, dates, market supply, or facts absent from the records. For "
                "compensation, state when pay periods are unclear; do not compare unlike periods. Keep summaries to "
                "one or two short sentences. Also select up to one short, verbatim evidence excerpt for each dimension. "
                "Return only the required structured fields. Each evidence selection must include an existing posting id, the "
                "source field name, and a contiguous quote copied exactly from that field. Do not write a finding, "
                "inside the evidence selection: no paraphrase, explanation, count, company or location claim. For compensation, quote only the provided "
                "salary_evidence or an explicit pay-period phrase from the description; never infer a period. Leave a "
                "dimension empty when no direct evidence is present. The application verifies every quote against its "
                "source posting before display. "
                f"Batch {batch_index + 1} of {len(chunks)}; records={len(batch_jobs)}; "
                f"postings={json.dumps(compact, ensure_ascii=False)}"
            )
            return llm.with_structured_output(BatchAnalysis).invoke(prompt)

        try:
            # Every posting is analyzed in a bounded batch; summaries and verified excerpts are merged.
            # Deterministic computations remain the source of every numeric statistic.
            with ThreadPoolExecutor(max_workers=min(2, len(chunks))) as pool:
                futures = [pool.submit(analyze_batch, index, chunk) for index, chunk in enumerate(chunks)]
                batch_results = []
                for index, future in enumerate(futures):
                    try:
                        batch_analysis = future.result()
                        batch_results.append((index, _verify_batch_evidence(batch_analysis, chunks[index], target_currency, state.get("role", "")), batch_analysis))
                    except Exception as exc:
                        if "rate" in type(exc).__name__.lower() or "429" in str(exc):
                            batch_errors.append(f"Gemini batch {index + 1} hit the API rate limit; deterministic metrics were retained for that batch.")
                        else:
                            batch_errors.append(f"Gemini batch {index + 1} failed ({type(exc).__name__}); deterministic metrics were retained for that batch.")
            data["gemini_batches_succeeded"] = len(batch_results)
            data["gemini_batch_errors"] = batch_errors
            if not batch_results:
                raise RuntimeError("Gemini could not analyze any posting batch; using deterministic fallback.")
            merged_evidence = {
                dimension: [item for _, verified, _ in batch_results for item in verified[dimension]][:3]
                for dimension in ("demand", "compensation", "skills")
            }
            summary_fields = {
                "demand": "demand_summary",
                "compensation": "compensation_summary",
                "skills": "skills_summary",
            }
            merged_summaries: dict[str, list[str]] = {dimension: [] for dimension in summary_fields}
            for batch_index, _, batch_analysis in batch_results:
                for dimension, field in summary_fields.items():
                    summary = re.sub(r"\s+", " ", getattr(batch_analysis, field, "")).strip()
                    if dimension == "compensation" and summary:
                        # Keep qualitative sentences even if Gemini also returned numeric claims.
                        sentences = re.split(r"(?<=[.!?])\s+", summary)
                        summary = " ".join(
                            sentence for sentence in sentences
                            if not re.search(r"\d|[$€£₹]|\b(?:INR|USD|EUR|GBP|CAD|AUD)\b", sentence, re.I)
                        ).strip()
                    # Do not let model-authored numeric claims enter the market brief.
                    if summary and not re.search(r"\d|[$€£₹]|\b(?:INR|USD|EUR|GBP|CAD|AUD)\b", summary, re.I):
                        merged_summaries[dimension].append(f"Batch {batch_index + 1}: {summary}")
            data["gemini_batch_evidence"] = merged_evidence
            data["gemini_batch_summaries"] = merged_summaries
            data["gemini_batch_postings_analyzed"] = sum(len(chunks[index]) for index, _, _ in batch_results)
            brief = fallback_brief(state, data)
            brief.run_notes = [note for note in brief.run_notes if not note.startswith("Deterministic metrics are computed")]
            excerpt_counts = ", ".join(
                f"{dimension}: {len(merged_evidence[dimension])} evidence item(s), "
                f"{len(merged_summaries[dimension])} batch synthesis item(s)"
                for dimension in merged_evidence
            )
            excerpt_counts += f"; compensation data notes: {len(data['compensation_batch_notes'])} batch(es)"
            brief.run_notes.append(
                f"Gemini reviewed {data['gemini_batch_postings_analyzed']} postings across "
                f"{len(batch_results)} of {len(chunks)} batches. Structured summaries and source-verified evidence were "
                f"merged by dimension: {excerpt_counts}. Numeric figures are computed from retrieved postings."
            )
            brief.run_notes.extend(batch_errors)
            data["analysis_seconds"] = round(time.monotonic() - started, 2)
            data["search_seconds"] = state.get("search_seconds", 0)
            brief.run_notes.append(f"Elapsed time: {state.get('planning_seconds', 0):.1f}s planning; {data['search_seconds']:.1f}s searching; {data['analysis_seconds']:.1f}s analyzing and writing the brief.")
            return {"analysis": data, "brief": brief.model_dump(), "markdown": brief_markdown(brief)}
        except Exception as exc:
            data["llm_note"] = f"Gemini batch/merge analysis failed; deterministic fallback used ({type(exc).__name__})."
    brief = fallback_brief(state, data)
    data["analysis_seconds"] = round(time.monotonic() - started, 2)
    data["search_seconds"] = state.get("search_seconds", 0)
    brief.run_notes.append(f"Elapsed time: {state.get('planning_seconds', 0):.1f}s planning; {data['search_seconds']:.1f}s searching; {data['analysis_seconds']:.1f}s analyzing and writing the brief.")
    return {"analysis": data, "brief": brief.model_dump(), "markdown": brief_markdown(brief)}


def fallback_brief(state: ScoutState, d: dict[str, Any]) -> MarketBrief:
    n = d["count"]
    conf = "High" if n >= 30 else "Medium" if n >= 10 else "Low"
    salary = d.get("salary_band", "Insufficient disclosed salary data to recommend a numeric band")
    top_skills = [s for s, _ in d["skills"][:5]]
    insights = [
        Insight(finding=f"{n} unique postings were found; {d['recent_30d']} carry dates within the last 30 days.", confidence=conf, postings_behind=n, evidence="Adzuna results, deduplicated by listing ID/URL."),
        Insight(finding=f"{d['pay_share_pct']}% of retrieved postings disclosed salary. {d['salary_band']}.", confidence="Medium" if d["salary_count"] >= 10 else "Low", postings_behind=n, evidence=f"{d['salary_count']} of {n} listings had non-predicted salary fields; statistics use converted ranges grouped by explicitly stated pay period."),
        Insight(finding="Frequently mentioned skills: " + (", ".join(top_skills) if top_skills else "No skills could be counted reliably."), confidence=conf, postings_behind=n, evidence="Counted once per posting using normalized keyword matching."),
    ]
    batch_evidence = d.get("gemini_batch_evidence", {})
    dimension_names = ("demand", "compensation", "skills")
    for insight, dimension in zip(insights, dimension_names):
        summaries = d.get("gemini_batch_summaries", {}).get(dimension, [])
        if summaries:
            insight.evidence += " Gemini batch synthesis (qualitative; numeric metrics are computed from all retrieved listings): " + " ".join(summaries)
        excerpts = batch_evidence.get(dimension, [])
        for item in excerpts:
            quote = re.sub(r"([\\`*_{}\[\]()#+.!|>])", r"\\\1", item["quote"].replace("\n", " "))
            if item["field"] == "salary_evidence":
                insight.evidence += f' Verified Adzuna salary fields [{item["posting_id"]}]: {quote}.'
            else:
                insight.evidence += f' Gemini-verified source excerpt [{item["posting_id"]}]: “{quote}”.'
    compensation_notes = d.get("compensation_batch_notes", [])
    if compensation_notes:
        insights[1].evidence += " Batch salary coverage and stated-period breakdown (computed from listings): " + " ".join(compensation_notes)
    outlook = d.get("hiring_outlook", "Competitive")
    outlook_reason = d.get("outlook_reason", "The API snapshot does not measure candidate supply.")
    date_range = state.get("search_plan", {}).get("date_range", "All available listings")
    notes = [f"Analyzed {n} unique postings across {d['chunks']} batch(es).", f"Search expansions used: {state.get('retry_count', 0)}.", f"Search date range: {date_range}; recency is measured as postings dated within 30 days.", "Salary values are converted to the selected currency. Stated pay periods are reported separately; period-unknown postings have a separate approximate distribution, which may mix unlike periods and is not a normalized salary band."]
    history = state.get("clarification_history", [])
    answers = state.get("answers", "")
    for exchange in history:
        asked = " | ".join(q.get("question", "") for q in exchange.get("questions", []))
        answered = "; ".join(f"{field}: {value}" for field, value in exchange.get("answers", {}).items())
        notes.append(f"Clarification questions: {asked}; answers: {answered or 'none recorded'}.")
    if state.get("clarifications") and not history:
        notes.append("Clarification was needed, but no completed answer was recorded: " + answers)
    plan_location = state.get("search_plan", {}).get("location", state.get("location", ""))
    if plan_location.lower() != state.get("location", "").lower(): notes.append(f"Search widened geographically from {state.get('location', '')} to {plan_location}.")
    notes.extend(state.get("error_notes", []))
    if d.get("llm_note"):
        notes.append(d["llm_note"])
    notes.append("Deterministic metrics are computed from retrieved listings; Gemini provides structured interpretation when configured.")
    summary = (
        f"The search found {n} postings for {state.get('role','the role')} in {state.get('location','the requested location')}. "
        f"This snapshot reflects current Adzuna listings returned for the requested geography, across {d.get('unique_employers', 0)} employers. "
        f"{d['recent_30d']} postings are dated within 30 days, and {d['salary_count']} disclosed a non-predicted salary."
    )
    return MarketBrief(role=state.get("role", ""), location=state.get("location", ""), summary=summary, insights=insights, recommendations=Recommendations(suggested_title=state.get("role", ""), salary_band=salary, top_skills=top_skills), hiring_outlook=outlook, outlook_reason=outlook_reason, run_notes=notes, postings_analyzed=n, generated_at=datetime.now(timezone.utc).isoformat())


def brief_markdown(brief: MarketBrief) -> str:
    out = [f"# Talent Market Brief: {brief.role} — {brief.location}", "", brief.summary, "", "## Insights"]
    for i in brief.insights: out.append(f"- **{i.confidence}** ({i.postings_behind} postings): {i.finding} {i.evidence}")
    out += ["", "## Recommendations", f"- **Suggested title:** {brief.recommendations.suggested_title}", f"- **Salary band:** {brief.recommendations.salary_band}", f"- **Skills:** {', '.join(brief.recommendations.top_skills) or 'Insufficient data'}", "", "## Hiring outlook", f"**{brief.hiring_outlook}.** {brief.outlook_reason}", "", "## Run notes"]
    out += [f"- {n}" for n in brief.run_notes]
    return "\n".join(out)


def _route_after_clarify(state: ScoutState) -> str: return "plan"

builder = StateGraph(ScoutState)
builder.add_node("check_clarity", _clarity)
builder.add_node("clarify", _clarify)
builder.add_node("plan", _plan)
builder.add_node("fetch", _fetch)
builder.add_node("broaden", _broaden)
builder.add_node("analyze", _analyze)
builder.add_edge(START, "check_clarity")
builder.add_conditional_edges("check_clarity", _route_clarity, {"clarify": "clarify", "plan": "plan"})
builder.add_edge("clarify", "check_clarity")
builder.add_edge("plan", "fetch")
builder.add_conditional_edges("fetch", _enough, {"broaden": "broaden", "analyze": "analyze"})
builder.add_edge("broaden", "fetch")
builder.add_edge("analyze", END)
graph = builder.compile(checkpointer=MemorySaver())


def start_run(payload: dict[str, Any], thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(payload, config=config)


def resume_run(answers: dict[str, str] | str, thread_id: str):
    return graph.invoke(Command(resume=answers), config={"configurable": {"thread_id": thread_id}})



