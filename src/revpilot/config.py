"""Application settings, loaded from environment variables and an optional `.env` file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://revpilot:revpilot@localhost:5433/revpilot"
    api_base_url: str = "http://localhost:8000"  # how the frontend server reaches the API
    public_api_url: str | None = None  # how a browser reaches the API (for doc links)
    cors_origins: str = "http://localhost:8501"

    # Machine learning
    model_dir: Path = Path("artifacts")
    gross_margin: float = Field(default=0.80, gt=0, le=1)

    # Generative AI
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-4-hydrogen"
    # Google Search grounding needs a paid Gemini tier; requests fall back to
    # ungrounded generation (clearly labelled) when it is unavailable.
    gemini_use_search: bool = True
    gemini_timeout_seconds: int = Field(default=120, gt=0)
    ai_cache_hours: int = Field(default=24, ge=0)
    ai_rate_limit_per_hour: int = Field(default=20, ge=1)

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

    @field_validator("gemini_api_key")
    @classmethod
    def blank_key_is_none(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None or not value.get_secret_value().strip():
            return None
        return value

    @property
    def lead_model_path(self) -> Path:
        return self.model_dir / "lead_scoring.joblib"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
