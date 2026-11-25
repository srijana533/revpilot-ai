from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from revpilot.api.main import create_app
from revpilot.data.synthetic import SyntheticDataset, generate
from revpilot.db.models import Base
from revpilot.db.session import get_session


@pytest.fixture(scope="session")
def small_dataset() -> SyntheticDataset:
    return generate(n_leads=2_000, months=12, seed=123)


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
def client(engine: Engine) -> Iterator[TestClient]:
    factory = sessionmaker(bind=engine)

    def _session() -> Iterator[Session]:
        with factory() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_session] = _session
    with TestClient(app) as test_client:
        yield test_client
