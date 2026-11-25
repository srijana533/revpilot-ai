# RevPilot AI

AI-powered go-to-market and revenue intelligence for SaaS teams.

RevPilot AI helps a SaaS company decide who to sell to, which leads to prioritise, what
customers cost to acquire, and which channels pay back. It combines a data platform,
machine-learning models and Gemini-powered research and strategy generation.

> **Status:** Phase 1 of 7 complete (foundation). See the [roadmap](#roadmap).

## Modules

| Module | What it does | Status |
| --- | --- | --- |
| AI Market Research | Competitors, pricing and positioning for a product, with cited sources | Planned |
| Customer Segmentation | Groups customers by value, engagement and fit | Planned |
| Lead Scoring | Scores every lead 0-100 and explains the score | Planned |
| GTM Dashboard | CAC, LTV, conversion, churn, revenue growth and ROI by channel | Planned |
| GTM Strategy Generator | Persona, positioning, pricing, channels, outreach templates, 30-day plan | Planned |

## Architecture

```mermaid
flowchart LR
    UI[Streamlit frontend] -->|HTTP / JSON| API[FastAPI backend]
    API --> DB[(PostgreSQL)]
    API --> ML[scikit-learn models]
    API --> LLM[Gemini API]
    Seed[Synthetic data generator] --> DB
```

* **Frontend** (`frontend/`): Streamlit pages. It only talks to the API, so it could be
  replaced by a React app without touching the backend.
* **Backend** (`src/revpilot/api/`): FastAPI with typed request and response models.
* **Database** (`src/revpilot/db/`): SQLAlchemy 2.0 models, Alembic migrations.
* **Data** (`src/revpilot/data/`): reproducible synthetic funnel data (see below).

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
```

### Why synthetic data?

No public dataset combines firmographics, engagement, conversions, subscriptions and
marketing spend for one business. The generator (`src/revpilot/data/synthetic.py`)
simulates two years of a B2B SaaS funnel with patterns that later modules must discover:

* A hidden buying intent drives engagement, and engagement drives conversion.
* Industry fit and company size change conversion odds. Mid-market converts best.
* Channels differ in lead quality and cost, so CAC ranges from about $190 (referral)
  to about $1,600 (events).
* Churn depends on plan and engagement, so LTV differs by segment.
* Lead volume grows month over month.

The same seed always produces the same data, and tests check that these patterns exist.

## Getting started

### Option A: everything in Docker

```bash
cp .env.example .env
docker compose up --build -d
docker compose exec api revpilot-seed
```

Open the app at http://localhost:8501 and the API docs at http://localhost:8000/docs.

### Option B: local Python (for development)

Requires Python 3.11+ and Docker (for Postgres only).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

docker compose up -d db        # Postgres on localhost:5433
alembic upgrade head           # create tables
revpilot-seed                  # load 5,000 synthetic leads

uvicorn revpilot.api.main:app --reload      # API on :8000
streamlit run frontend/Home.py              # UI on :8501
```

Postgres is exposed on port **5433** so it doesn't clash with a locally installed Postgres.

### Seeding options

```bash
revpilot-seed --reset                      # replace existing data
revpilot-seed --leads 20000 --seed 7       # bigger dataset, different random seed
revpilot-seed --no-db --csv-dir data/generated   # CSV export only
```

## Development

```bash
pytest                 # tests run on in-memory SQLite, no database needed
ruff check . && ruff format --check .
mypy
```

Schema changes:

```bash
alembic revision --autogenerate -m "describe the change"
alembic upgrade head
```

CI (GitHub Actions) runs lint, type checks and tests on Python 3.12 and 3.13, applies
migrations to a real Postgres, checks that no migration is missing, seeds data, and builds
the Docker image.

## Project structure

```
├── frontend/              Streamlit pages
├── migrations/            Alembic migrations
├── src/revpilot/
│   ├── api/               FastAPI app and routes
│   ├── data/              synthetic data generator and seeding CLI
│   ├── db/                SQLAlchemy models and sessions
│   └── config.py          settings from environment variables
├── tests/
├── docker-compose.yml
└── Dockerfile
```

## Roadmap

1. **Foundation** (done): project structure, Postgres, migrations, synthetic data, API, CI.
2. **Customer segmentation**: CSV upload with validation, clustering, named segments.
3. **Lead scoring**: trained classifier, 0-100 scores, per-lead explanations.
4. **GTM dashboard**: CAC, LTV, LTV:CAC, conversion, churn, growth, ROI.
5. **AI market research**: Gemini with Google Search grounding and cited sources.
6. **AI GTM strategy generator**: structured strategy and 30-day plan, PDF export.
7. **Deployment**: hosted demo on Render with Neon Postgres.

## License

MIT
