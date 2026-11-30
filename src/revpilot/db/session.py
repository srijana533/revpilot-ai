"""Engine and session management."""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from revpilot.config import get_settings


@lru_cache
def get_engine() -> Engine:
    url = get_settings().database_url
    # Fail fast (10 s) when the database is unreachable instead of hanging requests.
    connect_args = {"connect_timeout": 10} if url.startswith("postgresql") else {}
    # pool_pre_ping avoids errors when a hosted database drops idle connections.
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


@lru_cache
def get_sessionmaker() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request, always closed."""
    session = get_sessionmaker()()
    try:
        yield session
    finally:
        session.close()
