import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from tests.factories import FakeLLM, research_report, strategy
from tests.realdata import load_hand_built_olist, load_scoring_data

from revpilot.api.deps import ai_rate_limiter, lead_model_dep, llm_client_dep, settings_dep
from revpilot.api.main import create_app
from revpilot.config import Settings
from revpilot.data.seed import seed_database
from revpilot.data.synthetic import generate
from revpilot.data.tables import FunnelTables
from revpilot.db.models import Base
from revpilot.db.session import get_session
from revpilot.ingest.load import ingest
from revpilot.ml.lead_scoring import LeadScoringModel, train
from revpilot.services.models import train_all


@pytest.fixture(autouse=True)
def _reset_search_block() -> Iterator[None]:
    """Search refusal is remembered process-wide; don't let one test affect the next."""
    from revpilot.ai.client import reset_model_blocks, reset_search_block

    reset_search_block()
    reset_model_blocks()
    yield
    reset_search_block()
    reset_model_blocks()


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


@pytest.fixture
def olist_engine(engine: Engine) -> Engine:
    """Hand-built Olist-like funnel with numbers verified by hand (see tests/realdata.py)."""
    load_hand_built_olist(engine)
    return engine


@pytest.fixture
def demo_engine(seeded_engine: Engine, test_settings: Settings) -> Engine:
    """Synthetic demo data loaded into the canonical funnel tables (12 months)."""
    ingest(seeded_engine, "demo", test_settings, download=False)
    return seeded_engine


def _memory_engine() -> Engine:
    return create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


@pytest.fixture(scope="session")
def _trained_scoring(tmp_path_factory: pytest.TempPathFactory) -> tuple[Engine, Path]:
    """Train the lead and churn models once per test session (it takes ~20 s)."""
    source = _memory_engine()
    Base.metadata.create_all(source)
    model_dir = tmp_path_factory.mktemp("scoring_models")
    settings = Settings(_env_file=None, app_env="test", model_dir=model_dir)  # type: ignore[call-arg]
    load_scoring_data(source)
    train_all(source, settings, ["xeducation", "telco"])
    return source, model_dir


@pytest.fixture
def scored_engine(
    engine: Engine, test_settings: Settings, _trained_scoring: tuple[Engine, Path]
) -> Engine:
    """Synthetic X Education + Telco rows with trained models and stored scores."""
    source, model_dir = _trained_scoring
    src = source.raw_connection()
    dst = engine.raw_connection()
    try:
        src.driver_connection.backup(dst.driver_connection)  # type: ignore[union-attr]
    finally:
        src.close()
        dst.close()
    test_settings.model_dir.mkdir(parents=True, exist_ok=True)
    for file in model_dir.glob("*.joblib"):
        shutil.copy(file, test_settings.model_dir / file.name)
    return engine
