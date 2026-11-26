from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from tests.factories import FakeLLM, research_report, strategy

from revpilot.api.deps import ai_rate_limiter, lead_model_dep, llm_client_dep, settings_dep
from revpilot.api.main import create_app
from revpilot.config import Settings
from revpilot.data.seed import seed_database
from revpilot.data.synthetic import generate
from revpilot.data.tables import FunnelTables
from revpilot.db.models import Base
from revpilot.db.session import get_session
from revpilot.ml.lead_scoring import LeadScoringModel, train


@pytest.fixture(scope="session")
def small_dataset() -> FunnelTables:
    return generate(n_leads=2_000, months=12, seed=123)


@pytest.fixture(scope="session")
def trained_model(small_dataset: FunnelTables) -> LeadScoringModel:
    return train(small_dataset)


@pytest.fixture
def engine() -> Iterator[Engine]:
    """Fresh in-memory SQLite database per test, with the full schema."""
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def seeded_engine(engine: Engine, small_dataset: FunnelTables) -> Engine:
    seed_database(engine, small_dataset)
    return engine


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="test",
        model_dir=tmp_path / "artifacts",
        gemini_api_key=None,
        ai_cache_hours=24,
        ai_rate_limit_per_hour=100,
    )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(outputs=[research_report(), strategy(budget=10_000)])


@pytest.fixture
def app(engine: Engine, test_settings: Settings) -> Iterator[FastAPI]:
    factory = sessionmaker(bind=engine)

    def _session() -> Iterator[Session]:
        with factory() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_session] = _session
    app.dependency_overrides[settings_dep] = lambda: test_settings
    ai_rate_limiter.reset()
    yield app
    ai_rate_limiter.reset()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def scoring_client(
    app: FastAPI, seeded_engine: Engine, trained_model: LeadScoringModel
) -> Iterator[TestClient]:
    app.dependency_overrides[lead_model_dep] = lambda: trained_model
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def ai_client(app: FastAPI, seeded_engine: Engine, fake_llm: FakeLLM) -> Iterator[TestClient]:
    app.dependency_overrides[llm_client_dep] = lambda: fake_llm
    with TestClient(app) as test_client:
        yield test_client
