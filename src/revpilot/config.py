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

    # The hosted benchmark remains usable until a durable company database is configured.
    workspaces_enabled: bool | None = None

    @property
    def company_workspaces_available(self) -> bool:
        if self.workspaces_enabled is not None:
            return self.workspaces_enabled
        return self.app_env != "production"

    # Data
    raw_data_dir: Path = Path("data/raw")
    # Download and load the Kaggle datasets on bootstrap; demo data is the fallback.
    ingest_real_data: bool = True
    # Optional: public Kaggle datasets download anonymously, but a token avoids limits.
    kaggle_username: str | None = None
    kaggle_key: SecretStr | None = None

    # Machine learning
    warm_models_on_api_start: bool = False
    model_dir: Path = Path("artifacts")
    gross_margin: float = Field(default=0.80, gt=0, le=1)

    # Generative AI
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-4-hydrogen"
    # Tried in order when the main model is overloaded or out of quota.
    gemini_fallback_models: str = "gemini-3.5-flash,gemini-3.8-flash,gemini-3.5-flash-lite"
    # Google Search grounding needs a paid Gemini tier; requests fall back to
    # ungrounded generation (clearly labelled) when it is unavailable.
    gemini_use_search: bool = True
    gemini_timeout_seconds: int = Field(default=150, gt=0)  # per HTTP request
    gemini_total_timeout_seconds: int = Field(default=280, gt=0)  # per feature, all retries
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

    def model_path(self, module: str, dataset: str) -> Path:
        return self.model_dir / f"{module}_{dataset}.joblib"

    @property
    def gemini_fallback_list(self) -> tuple[str, ...]:
        return tuple(m.strip() for m in self.gemini_fallback_models.split(",") if m.strip())

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
