from pathlib import Path

from sqlalchemy import Engine

from revpilot.bootstrap import bootstrap
from revpilot.config import Settings
from revpilot.ingest.load import loaded_datasets


def test_bootstrap_demo_only_then_idempotent(engine: Engine, test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"ingest_real_data": False})
    assert bootstrap(engine, settings) == {"demo": "loaded"}
    assert loaded_datasets(engine) == {"demo"}
    assert settings.model_path("leads", "demo").exists()
    mtime = settings.model_path("leads", "demo").stat().st_mtime
    bootstrap(engine, settings)  # second start: nothing retrained
    assert settings.model_path("leads", "demo").stat().st_mtime == mtime


def test_bootstrap_survives_missing_real_data(  # type: ignore[no-untyped-def]
    engine: Engine, test_settings: Settings, tmp_path: Path, monkeypatch
) -> None:
    from revpilot.ingest import kaggle

    def offline(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        raise kaggle.DownloadError("offline")

    monkeypatch.setattr(kaggle, "download", offline)
    settings = test_settings.model_copy(update={"raw_data_dir": tmp_path / "raw"})
    status = bootstrap(engine, settings)
    assert status["demo"] == "loaded"
    assert all(status[k].startswith("failed") for k in ("olist", "xeducation", "telco"))


def test_bootstrap_can_defer_training(engine: Engine, test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"ingest_real_data": False})
    assert bootstrap(engine, settings, train_models=False) == {"demo": "loaded"}
    assert loaded_datasets(engine) == {"demo"}
    assert not settings.model_path("leads", "demo").exists()


def test_hosted_api_serves_while_models_warm(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from threading import Event

    from fastapi.testclient import TestClient

    from revpilot.api import main

    started, release = Event(), Event()

    def warm() -> None:
        started.set()
        release.wait(10)

    monkeypatch.setattr(main, "_warm_hosted_models", warm)
    monkeypatch.setattr(main, "get_settings", lambda: Settings(warm_models_on_api_start=True))
    with TestClient(main.create_app()) as client:
        try:
            assert started.wait(3)
            assert client.get("/openapi.json").status_code == 200
        finally:
            release.set()
