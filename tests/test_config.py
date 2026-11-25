import pytest

from revpilot.config import Settings


@pytest.mark.parametrize(
    "raw",
    ["postgres://u:p@host:5432/db", "postgresql://u:p@host:5432/db"],
)
def test_hosted_postgres_urls_use_psycopg(raw: str) -> None:
    settings = Settings(database_url=raw, _env_file=None)  # type: ignore[call-arg]
    assert settings.database_url == "postgresql+psycopg://u:p@host:5432/db"


def test_explicit_driver_is_kept() -> None:
    url = "sqlite+pysqlite:///local.db"
    assert Settings(database_url=url, _env_file=None).database_url == url  # type: ignore[call-arg]


def test_cors_origins_are_split() -> None:
    settings = Settings(cors_origins="http://a.com, http://b.com,", _env_file=None)  # type: ignore[call-arg]
    assert settings.cors_origin_list == ["http://a.com", "http://b.com"]
