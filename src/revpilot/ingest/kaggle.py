"""Download Kaggle datasets over the public API.

Public datasets download anonymously; if KAGGLE_USERNAME / KAGGLE_KEY are set they are
used (basic auth), which avoids anonymous rate limits. Files already present are not
downloaded again, so manually placed files also work (offline use).
"""

import io
import logging
import zipfile
from pathlib import Path

import httpx

from revpilot.ingest.catalog import DatasetInfo, KaggleSource

logger = logging.getLogger(__name__)

API = "https://www.kaggle.com/api/v1/datasets/download/{slug}"


class DownloadError(RuntimeError):
    pass


def missing_files(source: KaggleSource, raw_dir: Path) -> list[str]:
    folder = raw_dir / source.folder
    return [f for f in source.files if not (folder / f).exists()]


def download(
    source: KaggleSource,
    raw_dir: Path,
    username: str | None = None,
    key: str | None = None,
    timeout: float = 600,
) -> Path:
    folder = raw_dir / source.folder
    if not missing_files(source, raw_dir):
        logger.info("Using cached files for %s in %s", source.slug, folder)
        return folder

    auth = (username, key) if username and key else None
    logger.info("Downloading %s from Kaggle%s", source.slug, "" if auth else " (anonymous)")
    try:
        response = httpx.get(
            API.format(slug=source.slug), auth=auth, follow_redirects=True, timeout=timeout
        )
    except httpx.HTTPError as exc:
        raise DownloadError(f"Could not reach Kaggle for {source.slug}: {exc}") from exc
    if response.status_code in (401, 403):
        raise DownloadError(
            f"Kaggle refused {source.slug} (HTTP {response.status_code}). Accept the dataset's "
            "rules on its Kaggle page, or set KAGGLE_USERNAME and KAGGLE_KEY."
        )
    if response.status_code != 200:
        raise DownloadError(f"Kaggle returned HTTP {response.status_code} for {source.slug}")

    try:
        archive = zipfile.ZipFile(io.BytesIO(response.content))
    except zipfile.BadZipFile as exc:
        raise DownloadError(f"Kaggle did not return a zip file for {source.slug}") from exc

    folder.mkdir(parents=True, exist_ok=True)
    for member in archive.infolist():
        # Guard against paths escaping the target folder (zip-slip).
        target = (folder / member.filename).resolve()
        if not target.is_relative_to(folder.resolve()):
            raise DownloadError(f"Unsafe path in archive: {member.filename}")
    archive.extractall(folder)

    if still_missing := missing_files(source, raw_dir):
        raise DownloadError(f"{source.slug} is missing expected files: {still_missing}")
    logger.info("Downloaded %s (%.1f MB)", source.slug, len(response.content) / 1e6)
    return folder


def ensure_downloaded(
    dataset: DatasetInfo, raw_dir: Path, username: str | None = None, key: str | None = None
) -> None:
    for source in dataset.kaggle:
        download(source, raw_dir, username, key)
