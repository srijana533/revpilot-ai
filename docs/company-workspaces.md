# Company workspaces

RevPilot keeps the public benchmark/demo workflow at its original URLs. An authenticated session can switch those URLs to company views from the sidebar. Company records, assumptions, calculated metrics, saved strategies and analyst history are separate from the legacy benchmark tables.

## Local evaluation

1. Apply Alembic migrations and start the API and frontend as described in the project README.
2. Open **Settings**, register with an email address and a password of at least 12 characters, then create a workspace.
3. Complete or skip unknown fields in **Company Profile**, **Business Details**, **Connect Data**, **Review Analytics** and **Launch Workspace**. The workspace stores progress. Members use a one-use expiring invite created by a manager.
4. Open **Data & Integrations**, choose the import type and download its header template. Upload a UTF-8 CSV or the first worksheet of an XLSX workbook, map columns, review validation and confirm.
5. Open the company pages or switch back to public benchmarks using **Data workspace**.

Raw files are parsed and not stored. The workspace stores accepted mapped values under an import ID. Each input can have up to 5 MB, 10,000 nonblank data rows and 48 columns. A workspace supports 40,000 active rows. Required identifiers must be stable across exports. Duplicate identifiers are skipped for the same workspace and dataset type. Campaigns deduplicate by campaign ID and date. For corrections, delete the old import and reimport corrected rows. Formulas and externally linked workbooks are rejected.

Revenue and sales imports are alternative sources for company revenue, with revenue taking precedence. Marketing expenditure imports take precedence over campaign costs. Dates use YYYY-MM-DD and money uses the company reporting currency. Include a converted-customer ID on each converted lead for unique customer count and CAC. Lead conversion rate uses the lead cohort. Coverage must match before spend and lead figures are combined. Missing inputs remain unavailable. Planning inputs and model figures carry provenance labels.

## Workspace permissions

| Operation | Owner | Admin | Member |
| --- | --- | --- | --- |
| Read company pages and analytics | Yes | Yes | Yes |
| Use company analyst | Yes | Yes | Yes |
| Manage profile, assumptions, imports and company strategies | Yes | Yes |  |
| Create a member invitation | Yes | Yes |  |
| Create an admin invitation or revoke membership | Yes |  |  |
| Export or delete the workspace | Yes |  |  |

Passwords use salted scrypt and API sessions use short-lived opaque bearer tokens stored by hash. The Streamlit session keeps the bearer token server-side. Refreshing or reconnecting to a different frontend process may require signing in again. Contact sharing for invitation codes takes place outside the application. Email verification, email delivery, password recovery and SSO require additional identity infrastructure. The API authorizes membership on each company request. The process-local rate limiter is suitable for the current single-instance deployment. Scale-out needs shared throttling and bounded model workers.

## API

The following families are mounted under the existing `/api/v1` API. The external Render URL keeps its existing additional `/api` prefix.

- `/accounts/register`, `/accounts/login`, `/accounts/logout`, `/accounts/me`
- `/workspaces`, `/workspace-invites/accept`, and `/workspaces/{id}` profile, business, onboarding, assumptions, member, and invite endpoints
- `/workspaces/{id}/imports` history, template, inspect, preview, confirm and deletion endpoints, plus `/import-types`
- `/workspaces/{id}/analytics`, `/plan`, `/forecast`, `/prediction/{task}`, and `/segments`
- `/workspaces/{id}/analyst`, `/strategies`, `/integrations`, `/audit`, and `/export`

Company predictions use a chronological holdout and reject insufficient or weakly discriminative training data. The inputs and target must describe the same outcome horizon. The model only returns scores for newer unlabeled rows. The company analyst selects evidence through RevPilot calculations and renders only server-computed numbers. Gemini is optional for ordering evidence and drafting qualitative strategy recommendations. Enable it only for appropriate company inputs. Model deployment still uses the existing `GEMINI_API_KEY` and fallback settings.

The external connector catalog defines expected capabilities for HubSpot, Stripe, Google Ads, Meta Ads, Salesforce and Google Analytics. All are marked **Awaiting configuration**. Provider OAuth adapters, encrypted token storage, sync jobs and webhook handling need implementation and provider configuration before any connection can be activated. CSV and XLSX imports are independent.

## Production rollout

The migrations are additive and can be applied to a populated benchmark database. Keep both revision files in any rollback image because hosted startup runs `alembic upgrade head` and must recognize the database's current revision. Downgrading the workspace migrations deletes private records, so a database downgrade is suitable for disposable QA databases only.

`APP_ENV=production` defaults to keeping company accounts and private API routes disabled. Existing public routes continue to work. Set `WORKSPACES_ENABLED=true` on the API and frontend after configuring a durable PostgreSQL database with backups, verifying HTTPS, and running the migrations. The existing Render service passes environment variables to both processes. Keep the original `DATABASE_URL` variable name. The current deployment's free database has a scheduled expiration and is unsuitable for retaining company data.

Existing uploads use the benchmark service's original endpoints and schemas. Company settings do not change the demo. Build and smoke-test against a separate database before merging changes into the branch Render watches. On a fresh hosted instance, the API becomes healthy before it trains missing benchmark models. Wait for the demo lead, X Education lead, and Telco churn model endpoints to return HTTP 200 before running the full post-deploy smoke suite.

## QA commands

- `pytest --cov=revpilot --cov-fail-under=80`
- `ruff check .`, `ruff format --check .`, and `mypy`
- `alembic upgrade head` and `alembic check`
- `python scripts/smoke_test.py --base-url <qa-api>`
- `python scripts/workspace_smoke_test.py --qa-only --base-url <qa-api>`
- `python scripts/ui_smoke_test.py` and `python scripts/ui_theme_check.py --base-url <qa-frontend>`
- `python scripts/ui_workspace_check.py --qa-only --base-url <qa-frontend>`. Install Playwright and Chromium or set `CHROMIUM_EXECUTABLE`.
- `docker build -t revpilot:qa .`

Workspace smoke scripts create disposable QA accounts and records. Use a dedicated QA instance.
