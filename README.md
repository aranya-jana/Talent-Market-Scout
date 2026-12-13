# Talent Market Scout

A human-in-the-loop job-market research app built with LangGraph, LangChain, Adzuna, Gemini, Pydantic, and Streamlit.

## API credentials

- Adzuna: register at https://developer.adzuna.com/ and copy your App ID and App Key.
- Gemini: create an API key in Google AI Studio at https://aistudio.google.com/.
- Copy `.env.example` to `.env`, then replace the placeholders. Never commit `.env` or share keys in chat.

The default model is `gemini-3.8-flash`. Set `GEMINI_MODEL` to another Flash model available to your AI Studio account if needed.

## Run locally (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app/ui.py
```

Restart Streamlit after changing `.env`.

## Deploy on Streamlit Community Cloud

1. Upload project files to GitHub.
2. Create an app at https://share.streamlit.io/ and choose `app/ui.py` as the main file.
3. In **Settings → Secrets**, add:
   ```toml
   ADZUNA_APP_ID = "your_ADZUNA_APP_ID"
   ADZUNA_APP_KEY = "your_ADZUNA_APP_KEY"
   GEMINI_API_KEY = "your_GEMINI_API_KEY"
   GEMINI_MODEL = "gemini-3.8-flash"
   ```
4. Reboot the app. Never store API keys in the repository.

Adzuna and Gemini may provide free quotas, but usage limits and terms are controlled by the providers and can change. Check your account dashboards; do not assume usage beyond a free allowance is free.

## Agent workflow

`START → check_clarity → (clarify interrupt | plan) → fetch → (broaden → fetch, max twice | analyze) → END`.

`ScoutState` carries user input, clarification history, plan, postings, retries, metrics, errors, and the final brief. `MemorySaver` resumes clarification on the same thread in the running process. Gemini chooses Adzuna title queries through the bound `search_jobs` LangChain `@tool`; the graph executes those calls in parallel, deduplicates results, then uses new related title variants plus a wider radius for at most two search expansions. The UI lets the user choose a target from 50 to 250 and a date range. When more than 200 postings are collected, Pydantic `BatchAnalysis` outputs are generated for disjoint batches of at most 200. Gemini returns qualitative synthesis and evidence selections for demand, compensation, and skills; successful batch outputs are merged into the matching brief insights, and evidence excerpts are checked against their source listing and requested role before display. If Gemini returns no safe compensation summary, the app adds a clearly labeled pay disclosure and stated-period breakdown computed from that batch's listings. Exact counts, salary statistics, and skill counts are computed deterministically from retrieved records. Salary values are converted to the selected currency. Explicit pay periods are reported separately; listings without a stated period are shown as a separate approximate range, average, median, and middle 50% with a warning that different pay periods may be mixed. Those unknown-period figures are not a standardized salary band. Deterministic metrics and a structured fallback remain available if Gemini fails.

## Limitations

Adzuna results reflect listings available through its API and may be sparse or duplicated. Salary fields can be missing or unclear about pay period; approximate statistics for period-unknown listings may combine hourly, monthly, or annual values and must not be read as a normalized salary band. Currency uses the Frankfurter reference-rate API when conversion is needed. Hiring outlook is a demand-side heuristic; the feed does not measure candidate supply. Gemini qualitative summaries can miss context; the numeric metrics remain deterministic and source-based. Keyword skill counts can miss synonyms or context. `MemorySaver` is in-memory and will not survive service restarts; a public multi-user deployment should use durable checkpoints and per-user thread isolation.

See `samples/` for illustrative sample shapes and `WRITEUP.md` for architecture and failure modes.
