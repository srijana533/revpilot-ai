"""Application settings, loaded from environment variables and an optional `.env` file."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://revpilot:revpilot@localhost:5433/revpilot"
    api_base_url: str = "http://localhost:8000"
    cors_origins: str = "http://localhost:8501"
    gemini_api_key: SecretStr | None = None

    @field_validator("database_url")
    @classmethod
    def use_psycopg_driver(cls, value: str) -> str:
        """Hosted Postgres providers hand out `postgres://` or `postgresql://` URLs.

        SQLAlchemy would pick the psycopg2 driver for those, but we ship psycopg 3.
        """
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value[len(prefix) :]
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
