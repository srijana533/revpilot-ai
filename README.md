# RevPilot AI

**A go-to-market decision platform: how to market, acquire and retain customers, decided from real data.**

RevPilot AI loads three real public datasets, measures what happened, explains why, and turns that
into ranked decisions: which channels to fund and by how much, which leads to call, which customers
to save and how. Every number in the app is labelled with where it comes from.

![CI](https://github.com/<your-username>/revpilot-ai/actions/workflows/ci.yml/badge.svg)

## Data

| Dataset | Real or synthetic | Size | Used for | Licence |
| --- | --- | --- | --- | --- |
| [Olist marketing funnel](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist) + [Brazilian e-commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) | Real (BRL) | 8,000 MQLs, 842 closed deals, 112k order items, 3,000 sellers | Funnel, channels, revenue, segments, budget, forecast | CC BY-NC-SA 4.0 |
| [X Education lead scoring](https://www.kaggle.com/datasets/amritachatterjee09/lead-scoring-dataset) | Real (INR) | 9,240 leads | Lead scoring, lead-source economics | Not stated by uploader |
| [IBM Telco customer churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) | Real (USD) | 7,043 customers | Churn prediction, retention plays | IBM sample data |
| Synthetic B2B SaaS demo | Synthetic (USD) | 5,000 leads, 2 years | Fallback, tests, the original demo pages | Generated |

The datasets download anonymously from Kaggle on first start (`revpilot-ingest` / `revpilot-bootstrap`).
The licences allow non-commercial use, which covers a portfolio project.

### What is real and what is estimated

No public dataset contains marketing spend or a company's own margin. RevPilot never hides that:

| Label | Meaning | Examples |
| --- | --- | --- |
| 🟢 Actual | Counted from the data | Leads, conversions, conversion rate, seller GMV, churned accounts, review scores |
| 🟡 Assumption | Editable in **Data → Datasets & Assumptions** | Cost per lead per channel, Olist take rate, revenue per enrolment, retention offer success rate |
| 🟠 Estimate | Actual data combined with assumptions | Spend, CAC, LTV, ROI, payback (on real data) |
| 🔵 Projection | Forward-looking calculation | Budget allocation outcomes, what-if scenarios, forecasts |
| 🟣 Model | Machine-learning prediction | Lead and churn probabilities, retention-play effects |
| 🤖 AI suggestion | Written by Gemini, not backed by a data point | Campaign ideas without cited facts |

Only the synthetic demo has recorded spend, so only there is CAC shown as actual.

**Break-even cost per lead** (conversion rate x value per conversion) is shown next to every assumed
cost per lead. It tells you the most you can pay for a lead in that channel without depending on the
cost assumption itself.

### Data quality handled at ingest

* Olist MQLs before Jan 2018 convert at 3% vs 14% after (closed-deal records start in Dec 2017), so
  funnel metrics default to 2018. Sparse and partial months at the edges of the sales export are
  excluded; canceled and unavailable orders don't count as revenue.
* Only 46% of Olist's closed deals ever sold anything, so a conversion is valued at
  LTV x activation rate. Without that, ROI would be overstated about twofold.
* X Education's sales-recorded columns (Tags, Lead Quality, Last Activity) are excluded: they are
  filled in after contact and leak the outcome (AUC 0.97 with them, which would be fiction).
  Sources converting at 85%+ (Reference, Welingak) are flagged as likely recording artefacts and
  kept out of budget recommendations.
* Leads with no recorded source ("unknown") are never recommended for budget: you can't buy more of them.

Each dataset's notes are shown on every page that uses it.

## Features

**Decide**

| Page | What it does |
| --- | --- |
| 🏁 Growth Goal Planner | "I have ₹5 lakh and want 500 new customers in 3 months: can I, and how?" Enter a budget, a customer target and a deadline (plus, optionally, your conversion rate, revenue per customer, sales cycle and costs per lead). Get a feasibility verdict, leads needed, max affordable cost per lead and CAC, a channel split, weekly targets, conservative/realistic/optimistic scenarios, the budget needed, levers to close the gap, a 30/60/90-day roadmap, risks and every assumption. Plan in INR, USD, BRL or five other currencies with an editable FX rate. Instant: no AI call. Hands the goal to the AI Marketing Strategy and the AI Analyst. |
| ⚡ Action Centre | Ranked actions across models: customers worth a retention offer (with the play most likely to work and the expected net value), leads to call now, channels to grow or cut. |
| 🎯 Budget Optimizer & What-if | Enter a monthly budget and get the channel split with projected leads, conversions (with 90% range), CAC and value, compared with your current mix. What-if planner for budget, conversion, churn and ARPA changes. Revenue forecast with a backtest. |
| 🚀 AI Marketing Strategy | A full marketing plan: channel strategy, positioning, messaging by segment, content ideas, campaigns, acquisition, conversion and retention improvements, competitor opportunities (web-grounded when competitors are given) and a 30/60/90-day execution plan. Exports to PDF and Markdown. |
| 💬 AI Analyst | Ask questions in plain English. Gemini calls RevPilot's calculations as tools and may quote only their results; each answer shows the calls it used. |

**Analyse**: Revenue & Channels, Lead Scoring (X Education), Churn & Retention (Telco), Customer
Segmentation. **AI research**: Market Research and a GTM Strategy Generator. **Data**: datasets,
quality notes and the assumption editor.

### How the AI is kept honest

1. RevPilot computes the facts: channel economics, the optimizer's budget split, trends, lead and
   churn drivers. Each fact gets an ID and a provenance tag.
2. The budget allocation comes from the deterministic optimizer. The AI's output schema has no
   fields for budgets, ROI or forecasts.
3. The AI must cite fact IDs for each recommendation. The server removes unknown IDs, flags
   channels that aren't in the data, checks that all three plan phases exist, and lists any
   percentage or amount in the text that doesn't match a computed fact.
4. Recommendations without valid evidence are shown as 🤖 AI suggestions.

## Decision methods

**Budget optimizer.** Value per unit of spend = conversion rate x value per conversion / cost per
lead. Channels are ranked by the *pessimistic* end of their 90% conversion interval, so small
channels don't win on luck. Each channel is capped at 2x its historical monthly spend (its proven
scale) and 50% of the budget, then filled best-first. Money beyond proven scale is flagged. When no
channel pays back at the current assumptions, the result says so instead of pretending.

**Growth Goal Planner.** Uses the same channel eligibility and greedy allocation as the optimizer,
ranked by customers per unit of spend (or customer value). Leads convert after the sales cycle
(average days to convert in the data, or yours), so leads are only bought until a sales cycle
before the deadline. Proven scale is 2x each channel's historical weekly lead volume. Your
conversion rate and revenue per customer, when given, rescale every channel so the mix matches them.
Scenarios move conversion and cost per lead by ±20% (editable), and "budget needed" is the smallest
budget whose split reaches the target (bisection). Verdicts: *feasible* when the conservative case
hits the target within proven scale, *at risk* when only the realistic case does or it needs
unproven volume, *not feasible* otherwise.

**Currencies.** Datasets keep their own currency (Olist BRL, X Education INR, Telco and demo USD).
Planning in another currency converts with a reference rate (ECB, dated) that you can edit; converted
values are labelled as assumptions, never as historical figures.

**Unit economics.** Monthly churn is measured: an account is lost after 3 months with no revenue,
and months too recent to confirm are excluded. LTV = monthly value per account (ARPA x take rate or
margin) / churn, with the lifetime capped at 60 months.

**Forecast.** Damped drift on log revenue with a 1,000-run bootstrap. A straight trend line was
tested first and rejected: in rolling backtests it had 63% error on Olist and missed its own 80%
band 17 times out of 21. Damped drift has 17% error with 20 of 21 months inside the band (Olist)
and 3.7% error on the demo. The page shows these backtest figures.

**Lead and churn models.** Logistic regression with spline terms; gradient boosting is trained as a
benchmark and reported. Validation is 5-fold cross-validation (these datasets have no dates). Stored
scores are out-of-fold, so no lead or customer is scored by a model that saw its own outcome. Each
score breaks down exactly into per-feature reasons.

| Model | ROC AUC | Benchmark (GBM) | Top 10% vs average |
| --- | --- | --- | --- |
| X Education lead scoring | 0.872 | 0.870 | 95.6% vs 38.5% enrol |
| Telco churn | 0.849 | 0.834 | 75.9% vs 26.5% churn |

**Retention plays.** For each at-risk customer, the model tests levers (1-year contract, online
security, tech support, automatic payment) and recommends the one with the largest drop in predicted
risk. This is an association in historical data, not a proven effect; the UI says so. Customers are
contacted only when probability x save rate x monthly charges x retained months x margin exceeds the
offer cost.

## Architecture

```mermaid
flowchart LR
    K[Kaggle] -->|revpilot-ingest| I[Ingest: clean, map, summarise]
    I --> DB[(PostgreSQL)]
    DB --> S[Services: economics, optimizer, what-if, forecast, actions]
    DB --> M[Scoring models]
    S --> API[FastAPI]
    M --> API
    API --> AI[Gemini: marketing plan, analyst tools, research]
    API --> UI[Streamlit]
```

* Raw data is loaded once into canonical tables (`gtm_leads`, `gtm_account_months`) with
  precomputed monthly summaries (`gtm_monthly`, `gtm_segment_monthly`). Requests run SQL aggregates,
  never full-table loads. Postgres loads use `COPY` (112k sales rows in about a second).
* The same analytics code serves every funnel dataset; channel, account and revenue labels come from
  the dataset registry (e.g. Olist "MQL", "seller", "Seller GMV").
* Model scores are precomputed into `entity_scores`, so action lists are plain SQL queries.

| Layer | Location |
| --- | --- |
| Ingest | `src/revpilot/ingest/` (Kaggle download, per-dataset cleaning, canonical builders) |
| Services | `src/revpilot/services/` (analytics, assumptions, currency, decisions, forecast, models, planner) |
| Models | `src/revpilot/ml/` (generic explainable scoring, segmentation, legacy demo model) |
| AI | `src/revpilot/ai/` (Gemini client with tool calling, marketing plan, analyst, research) |
| API | `src/revpilot/api/` (FastAPI routes, OpenAPI docs at `/docs`) |
| Frontend | `frontend/` (`Home.py` navigation, pages in `views/`, logos in `assets/`), helpers in `src/revpilot/ui/` |
| Design system | Light and dark themes in `.streamlit/config.toml`; matching tokens, card styles and the sidebar Appearance switcher (Light / Dark / Auto) in `src/revpilot/ui/theme.py` |

## Getting started

### Docker (recommended)

```bash
cp .env.example .env          # optional: GEMINI_API_KEY for AI features
docker compose up --build -d
```

The first start migrates the database, downloads the three Kaggle datasets (~45 MB), loads them and
trains the models (a few minutes). Later starts skip what's done.

* App: http://localhost:8501
* API docs: http://localhost:8000/docs

### Local development

Requires Python 3.12+ and Docker (for Postgres only).

```bash
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
docker compose up -d db          # Postgres on localhost:5433
alembic upgrade head
revpilot-bootstrap               # demo + real data + models
uvicorn revpilot.api.main:app --reload
streamlit run frontend/Home.py
```

| Command | Purpose |
| --- | --- |
| `revpilot-bootstrap` | First-start setup; safe to run on every start |
| `revpilot-ingest [olist xeducation telco demo]` | (Re)load datasets and retrain their models |
| `revpilot-ingest --no-download` | Use only files already in `data/raw` (offline) |
| `revpilot-seed --reset` | Regenerate the synthetic demo |

Set `INGEST_REAL_DATA=false` to run on demo data only. AI features need a free Gemini key from
https://aistudio.google.com/apikey; everything else works without one.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/datasets` | Loaded datasets, provenance, quality notes, assumptions |
| PUT / DELETE | `/api/v1/datasets/{key}/assumptions` | Change (range-validated) or reset assumptions |
| GET | `/api/v1/metrics/overview?dataset=` | Revenue, accounts, churn, segments (+ Olist operations) |
| GET | `/api/v1/marketing/performance?dataset=` | Channel economics with per-field provenance |
| POST | `/api/v1/planner/goal` | Growth goal feasibility, split, weekly targets, scenarios, roadmap |
| GET | `/api/v1/currency/rates?base=` | Supported planning currencies and reference FX rates |
| POST | `/api/v1/decisions/budget` | Optimized budget split with projections |
| POST | `/api/v1/decisions/what-if` | Scenario vs current trajectory |
| GET | `/api/v1/decisions/actions` | Ranked retention and lead actions |
| GET | `/api/v1/forecast?dataset=` | P10/P50/P90 forecast with backtest |
| GET / POST | `/api/v1/scoring/{leads,churn}/...` | Model info, stored scores, score new rows, churn drivers |
| POST | `/api/v1/marketing/evidence` | The facts and allocation the AI would get (no AI call) |
| POST / GET | `/api/v1/marketing/plans` | Generate / list marketing plans; `/export?format=pdf` |
| POST | `/api/v1/analyst/ask` | AI Analyst with tool trace |

## Quality

```bash
pytest                              # 200 tests, no database, API key or Kaggle access needed
ruff check . && ruff format --check . && mypy
python scripts/smoke_test.py        # 20 checks against a running API
python scripts/ui_smoke_test.py     # renders every page
python scripts/ui_theme_check.py    # Light / Dark / Auto switcher in a real headless browser
python scripts/ui_screenshots.py --pages home goal_planner   # light + dark screenshots
```

* Economics are tested against a hand-built dataset with hand-calculated churn, activation, LTV,
  CAC, ROI and break-even cost per lead.
* The optimizer is tested for exact totals, caps, best-first filling and honest warnings; the
  forecast for ordered, widening bands and backtest accuracy; models for out-of-fold scoring and
  learning planted signals.
* AI features are tested with a fake LLM and a faked Gemini SDK: evidence IDs, untraceable figures,
  missing plan phases, caching, export, the tool-calling loop, model fallback and quota handling.
* With a real key, `python scripts/ai_live_test.py` runs every AI feature against Gemini and saves
  the responses to `artifacts/ai_live/`; `python scripts/ui_ai_check.py` renders the AI pages.

### Gemini on the free tier

Free-tier keys have small daily quotas per model, and popular models often return "busy" (503).
The client copes with both:

* **Busy models** get two retries, then the next model in `GEMINI_FALLBACK_MODELS` is tried. The
  report records which model actually answered.
* **Exhausted quotas (429)** are skipped until the reset time Google returns, so no request is
  wasted on them. When every model is out of quota, the API says so plainly.
* **Google Search grounding** needs a paid tier. After the first refusal it is skipped for an hour,
  and reports are labelled "not web-grounded".
* Each AI feature has an overall deadline (`GEMINI_TOTAL_TIMEOUT_SECONDS`, 280 s), so a request
  never hangs.
* CI runs all of this on Python 3.12 and 3.13, then downloads the real datasets into Postgres,
  checks they loaded, and runs both smoke tests.

## Deploy

`render.yaml` defines a Docker service that runs Streamlit and FastAPI. Set `DATABASE_URL` and
`GEMINI_API_KEY` in the Render environment. The public API documentation is at `/api/docs`.
The service seeds the demo on startup. To load the public datasets from a machine with the
raw files, run `revpilot-ingest --no-download` with the hosted `DATABASE_URL`.

## Limitations

* Spend and margins are assumptions for the real datasets; results are only as good as those inputs
  (which is why break-even cost per lead is shown).
* Retention-play effects are associations, not experiments. Test offers on a sample first.
* X Education has no dates, so lead recency and channel scale can't be measured.
* No user accounts: assumptions are shared by everyone using one deployment.
* The AI rate limiter is per process; a multi-instance deployment would move it to Redis.

## License

MIT (code). Datasets keep their own licences, listed above.
