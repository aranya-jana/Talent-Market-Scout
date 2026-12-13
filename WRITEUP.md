# Architecture and self-assessment

## Architecture

A Streamlit front end invokes a LangGraph `StateGraph`. Nodes validate clarity, ask for clarification when needed, plan the search, fetch jobs, route on coverage, and analyze results. Typed `ScoutState` holds inputs, clarification history, plan, results, retry count, metrics, and brief. Pydantic models validate the plan, postings, batch analysis, and final brief. A LangChain `@tool` wraps Adzuna. Gemini makes typed calls through the bound `search_jobs` tool to choose relevant Adzuna queries. If coverage is low, the graph broadens titles and radius for at most two expansions. The UI accepts a target and date range. When more than 200 postings are returned, disjoint batches of at most 200 are analyzed concurrently with a Pydantic `BatchAnalysis` schema. Gemini returns a qualitative synthesis plus selected evidence for demand, compensation, and skills; verified excerpts and the matching batch syntheses are merged into the corresponding brief insights. Numeric counts and statistics are computed deterministically from retrieved records, not by Gemini. If Gemini does not return a safe compensation synthesis, the brief includes a deterministic per-batch breakdown of salary disclosure and stated pay periods. Salary values are converted to the selected currency and grouped by period when the listing states it. Unknown-period postings get separate approximate average, median, and middle-50% statistics with a warning that the amounts may mix hourly, monthly, and annual values, so they do not form a normalized salary band. Final brief assembly remains in Python without an additional model call.

## Human-in-the-loop

`check_clarity` routes ambiguous roles or broad regions to `clarify`, which uses LangGraph `interrupt()`. Streamlit renders targeted questions and resumes with `Command(resume=answers)` using the same thread ID and `MemorySaver` checkpoint.

## Failure modes

Adzuna can return sparse/duplicate listings, omit salaries, or throttle requests. The selected target is a stop threshold, not a promise of result volume. Missing salaries are disclosed. Salary fields are converted to a chosen currency with reference rates and reported by stated pay period; approximate summaries for period-unknown values may mix hourly, monthly, and annual amounts and are explicitly not comparable salary bands. Hiring outlook is a demand-side heuristic and cannot measure candidate supply. Gemini may time out or fail structured output; deterministic metrics and a Pydantic fallback still produce a brief. Qualitative Gemini synthesis is grounded by selected listing excerpts, but numeric claims are kept in deterministic code. Keyword matching misses context and synonyms. `MemorySaver` does not persist across process restarts.

## Next steps

Add durable Postgres checkpointing, pay-period normalization and candidate-supply evidence, a stronger skills taxonomy, insight provenance, an editable search-plan pause, and per-user authentication/isolation before public use.
