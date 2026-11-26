# RevPilot AI

**AI-powered go-to-market and revenue intelligence for SaaS teams.**

RevPilot AI helps a SaaS company decide who to sell to, which leads to call first, what
customers cost to acquire, and which channels pay back. It combines a data platform,
machine-learning models and Gemini-powered research and strategy generation behind one API.

![CI](https://github.com/<your-username>/revpilot-ai/actions/workflows/ci.yml/badge.svg)

## Modules

| Module | What it does | How |
| --- | --- | --- |
| 🔎 **AI Market Research** | Competitors, pricing, positioning, target industries and segments for any product | Gemini with Google Search grounding, cited sources, JSON-schema output |
| 👥 **Customer Segmentation** | Upload a customer CSV and get named segments with a recommended action each | Row-level validation, K-Means with silhouette-based k, rule-based segment naming |
| 🎯 **Lead Scoring** | Scores every lead 0-100 with a grade and the reasons behind it | Logistic regression on mature leads, time-based validation, exact per-feature explanations |
| 📊 **GTM Dashboard** | CAC, LTV, LTV:CAC, conversion, churn, revenue growth, ROI and payback, by channel and period | Pandas metrics engine with unit-tested definitions, Plotly charts, auto insights |
| 🚀 **GTM Strategy Generator** | Persona, positioning, pricing tiers, channel budget, marketing plan, outreach templates, 30-day roadmap | Gemini structured output, grounded in the company's own channel CAC/LTV data, PDF export |

## Architecture

```mermaid
flowchart LR
    UI[Streamlit frontend] -->|REST / JSON| API[FastAPI backend]
    API --> DB[(PostgreSQL)]
    API --> ML[scikit-learn models]
    API --> LLM[Gemini API + Google Search]
    Boot[revpilot-bootstrap] -->|seed + train| DB
    Boot --> ML
```

| Layer | Location | Notes |
| --- | --- | --- |
| Frontend | `frontend/`, `src/revpilot/ui/` | Streamlit pages; talks to the backend only over HTTP |
| API | `src/revpilot/api/` | FastAPI, typed request/response models, OpenAPI docs at `/docs` |
| Analytics | `src/revpilot/analytics/` | GTM metric definitions as pure, tested functions |
| ML | `src/revpilot/ml/` | Segmentation, lead scoring, training CLI |
| AI | `src/revpilot/ai/` | Gemini client, prompts, schemas, caching, Markdown/PDF export |
| Data | `src/revpilot/db/`, `src/revpilot/data/`, `migrations/` | SQLAlchemy 2.0 models, Alembic migrations, synthetic data generator |

### Data model

```mermaid
erDiagram
    companies ||--o{ leads : "enters funnel as"
    leads ||--o| subscriptions : "converts to"
    companies {
        int id
        string industry
        int employee_count
        string size_band
        numeric annual_revenue_usd
        string country
        string region
    }
    leads {
        int id
        string channel
        date created_on
        int website_visits
        int email_opens
        int content_downloads
        bool demo_requested
        bool trial_started
        bool converted
        date converted_on
    }
    subscriptions {
        int id
        string plan
        numeric mrr_usd
        date started_on
        date churned_on
    }
    marketing_spend {
        date month
        string channel
        numeric spend_usd
    }
    ai_reports {
        int id
        string kind
        json input
        json output
        json sources
        string model
        int input_tokens
        int output_tokens
    }
```

## Design decisions

These are the choices worth discussing in an interview.

**Synthetic data with known patterns.** No public dataset combines firmographics,
engagement, conversions, subscriptions and marketing spend for one business. The
generator (`src/revpilot/data/synthetic.py`) simulates two years of a B2B SaaS funnel in
which a hidden buying intent drives engagement, engagement drives conversion, channels
differ in lead quality and cost, and churn depends on plan and engagement. Tests check that
these patterns exist, so the models have real signal to find. The same seed always gives
the same data.

**Lead scoring avoids label leakage.** A lead created last week that hasn't converted
isn't a "no" yet. The model trains only on leads older than the 90-day conversion window,
and it is validated on a time-based split: train on the past, test on the following months,
with the split on a date boundary so no day appears in both sets.

**Explainability over a small accuracy gain.** Logistic regression is served because its
log-odds break down exactly into per-feature contributions. Sales reps see "Trial started
+17 pts, Manufacturing −4 pts". A gradient-boosting benchmark is trained alongside it and
its AUC is reported, so the trade-off is visible. On the demo data the linear model wins
(AUC 0.79 vs 0.73; the top 10% of scores convert at 3.3x the average).

**Scores sales teams understand.** Each lead has a calibrated conversion probability and a
0-100 score, which is its percentile among historical leads. A score of 90 means "better
than 90% of leads".

**Segments get business names.** K-Means picks k by silhouette score. Each cluster is then
named from its centroid (spend vs engagement): *High-value*, *At-risk high-value*, *Likely
to convert*, *Potential*, *Low-engagement*. Duplicates are labelled by relative company size.
Employee count and revenue are merged into one size feature so size isn't counted twice.

**Uploads fail softly.** Uploaded CSVs are validated row by row. Bad rows are skipped and
listed ("Row 5: employee_count is not a number") instead of rejecting the whole file.
Common header names such as *Company Size* or *Revenue* are accepted.

**LLM output is treated as untrusted.** Every AI response must match a Pydantic JSON
schema. Business rules the schema can't express are checked in code, for example that
channel budgets add up to the user's budget (they are rescaled with a warning if not). User
input is fenced in tags, and the prompt tells the model to treat it as data. Prices are
never invented: the prompt requires "Not public" when a price isn't published.

**AI that costs little.** Identical requests within 24 hours are served from the
`ai_reports` table. AI endpoints are rate-limited per client IP. Tokens and latency are
logged and stored per report. Transient errors are retried with backoff. If the API key's
tier doesn't include Search grounding, the request falls back to an ungrounded answer and
the report says so.

**The strategy uses the company's own data.** The strategy generator receives per-channel
CAC, conversion and LTV from the dashboard's metrics engine, so its channel mix rests on
the company's real economics, not generic advice.

## Getting started

### Option A: everything in Docker (recommended)

```bash
cp .env.example .env          # optionally add GEMINI_API_KEY
docker compose up --build -d
```

The first start runs migrations, loads demo data and trains the lead scoring model.

* App: http://localhost:8501
* API docs: http://localhost:8000/docs

### Option B: local Python (for development)

Requires Python 3.12+ and Docker (for Postgres only).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

docker compose up -d db        # Postgres on localhost:5433
alembic upgrade head           # create tables
revpilot-bootstrap             # load demo data + train the model

uvicorn revpilot.api.main:app --reload      # API on :8000
streamlit run frontend/Home.py              # UI on :8501
```

Postgres is exposed on port **5433** so it doesn't clash with a locally installed Postgres.

### Enabling AI features

1. Create a free key at https://aistudio.google.com/apikey.
2. Set `GEMINI_API_KEY` in `.env` and restart the API (`docker compose up -d` or uvicorn).

On the free tier, Google Search grounding is not available. Market research then falls
back to the model's own knowledge and labels the report "Not web-grounded". With a paid
key, reports include live sources.

### CLI commands

```bash
revpilot-bootstrap                       # idempotent: seed if empty, train if no model
revpilot-seed --reset                    # replace data with fresh demo data
revpilot-seed --leads 20000 --seed 7     # bigger dataset, different random seed
revpilot-seed --no-db --csv-dir data/generated   # CSV export only
revpilot-train                           # retrain the lead scoring model from the database
```

## API

All features are REST endpoints (full schema at `/docs`):

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness and database check |
| GET | `/api/v1/overview` | Dataset summary |
| POST | `/api/v1/segmentation/upload` | Segment an uploaded CSV (`?k=` optional) |
| POST | `/api/v1/segmentation/database` | Segment the database's customers |
| GET | `/api/v1/segmentation/sample.csv` | Demo customers in upload format |
| GET | `/api/v1/leads/open` | Open pipeline, scored and explained, best first |
| POST | `/api/v1/leads/score` | Score up to 1,000 new leads |
| GET | `/api/v1/leads/model` | Model metrics, lift table, top coefficients |
| POST | `/api/v1/leads/model/retrain` | Retrain on the latest data |
| GET | `/api/v1/metrics/dashboard` | KPIs, monthly series, channel breakdown (`start`, `end`, `channels`, `gross_margin`) |
| POST | `/api/v1/ai/market-research` | Generate (or fetch cached) market research |
| POST | `/api/v1/ai/strategy` | Generate a GTM strategy |
| GET | `/api/v1/ai/reports` | Report history |
| GET | `/api/v1/ai/reports/{id}/export?format=md\|pdf` | Download a report |

## Metric definitions

| Metric | Definition |
| --- | --- |
| CAC | Marketing spend / new customers in the period |
| LTV | ARPA × gross margin / monthly churn rate |
| LTV:CAC | 3x or more is the usual SaaS benchmark |
| Conversion rate | Leads created in the period that converted |
| Churn rate | Customers lost in a month / customers active at its start, averaged |
| Revenue growth | MRR at period end vs MRR just before it |
| ROI | (New customers × LTV − spend) / spend |
| Payback | CAC / (ARPA × gross margin), in months |

## Quality

```bash
pytest                 # 85 tests on in-memory SQLite, no database or API key needed
ruff check . && ruff format --check .
mypy
python scripts/smoke_test.py       # against a running API
python scripts/ui_smoke_test.py    # renders every Streamlit page against a running API
```

* Unit tests cover metric definitions against hand-calculated numbers, data-generator
  invariants, validation edge cases, model leakage checks, explanation additivity, and the
  AI pipeline with a fake LLM and a mocked Gemini SDK (retries, fallback, citations).
* CI (GitHub Actions) runs lint, type checks and tests with an 80% coverage floor on Python
  3.12 and 3.13. It then migrates a real Postgres, checks no migration is missing, bootstraps,
  starts the API, runs both smoke tests, checks migrations downgrade cleanly, and builds the
  Docker image.

## Deploy (free tier)

1. **Database:** create a free Postgres on [Neon](https://neon.tech) and copy its connection
   string.
2. **App:** push this repo to GitHub. In [Render](https://render.com), choose *New → Blueprint*
   and select the repo. `render.yaml` creates two services from the same Docker image.
3. Set the environment variables Render asks for:
   * `revpilot-api`: `DATABASE_URL` (Neon URL), `GEMINI_API_KEY`, `CORS_ORIGINS` (the app's URL)
   * `revpilot-app`: `API_BASE_URL` and `PUBLIC_API_URL` (the API's URL)
4. On first start the API migrates, seeds demo data and trains the model by itself.
5. Check the deployment: `python scripts/smoke_test.py --base-url https://<your-api>.onrender.com`

Free Render services sleep when idle, so the first request after a while takes about a minute.

## Project structure

```
├── frontend/                Streamlit entry point and pages
├── migrations/              Alembic migrations
├── scripts/                 API and UI smoke tests
├── src/revpilot/
│   ├── ai/                  Gemini client, prompts, schemas, caching, export
│   ├── analytics/           GTM metrics engine
│   ├── api/                 FastAPI app, dependencies, routes
│   ├── data/                synthetic data generator, seeding, table loading
│   ├── db/                  SQLAlchemy models and sessions
│   ├── ml/                  segmentation, lead scoring, training
│   ├── ui/                  shared Streamlit helpers
│   ├── bootstrap.py         first-start setup
│   └── config.py            settings from environment variables
├── tests/
├── docker-compose.yml
├── Dockerfile
└── render.yaml
```

## Limitations and next steps

* The demo runs on synthetic data. Connecting a CRM (HubSpot or Salesforce) would replace
  the generator with real leads.
* No user accounts yet. Multi-tenant auth would scope data and reports per company.
* The rate limiter is in-memory per process. A multi-instance deployment would move it to
  Redis or the API gateway.
* Model versioning is a single file. A registry such as MLflow would track model history
  and allow rollback.

## License

MIT
