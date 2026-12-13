"""Shared pytest fixtures for scView backend tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from scview.config import Settings
from scview.dependencies import get_dataset_manager as _get_dm
from scview.dependencies import get_settings_dep as _get_settings
from scview.core.dataset_manager import DatasetManager
from scview.main import app


@pytest.fixture(scope="session")
def event_loop():
    """Use a single event loop for the whole test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(autouse=True)
def _no_ortholog_fetch(monkeypatch):
    """Human gene sets on mouse data map through HCOP orthologs, fetched on first use:
    tests never fetch it (a test that wants the table writes it or passes
    ``auto_download`` itself)."""
    from scview.core import orthologs

    monkeypatch.setattr(orthologs, "_auto_download", lambda: False)


@pytest.fixture(autouse=True)
def _no_crossref(monkeypatch):
    """The Discover search asks Crossref for the papers' authors (core/paper_authors.py):
    tests never reach it (every request fails as offline); a test that wants replies patches
    ``paper_authors.new_client`` itself."""
    import httpx

    from scview.core import paper_authors

    def offline(request):
        raise httpx.ConnectError("tests make no Crossref request")

    monkeypatch.setattr(paper_authors, "new_client",
                        lambda: httpx.Client(transport=httpx.MockTransport(offline)))
    monkeypatch.setattr(paper_authors, "_stores", {})


@pytest.fixture(autouse=True)
def _results_store_in_tmp(tmp_path: Path):
    """Every test's results store in its own tmp dir, never DATA_DIR, with its
    background writes finished before the next test points the store elsewhere."""
    from scview.core import results_store

    results_store.configure(tmp_path)
    yield
    results_store.flush()


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    """Create a temporary data directory with required subdirectories."""
    for subdir in ("uploads", "converted", "cache"):
        (tmp_path / subdir).mkdir()
    return tmp_path


@pytest.fixture()
def test_settings(tmp_data_dir: Path) -> Settings:
    """Settings wired to the temporary data directory.

    Force external integrations off so tests are hermetic regardless of the
    environment's .env (e.g. a populated DEEPINFRA_API_KEY would otherwise make
    the assistant endpoint hit the live LLM)."""
    return Settings(DATA_DIR=str(tmp_data_dir), DEEPINFRA_API_KEY="", RAG_DATABASE_URL="",
                    LLM_BASE_URL="", LLM_API_KEY="", LLM_CHAT_MODEL="", LLM_PROVIDER_NAME="")


@pytest.fixture()
def dataset_manager(tmp_data_dir: Path) -> DatasetManager:
    return DatasetManager(data_dir=str(tmp_data_dir))


@pytest_asyncio.fixture()
async def client(test_settings: Settings, dataset_manager: DatasetManager):
    """httpx AsyncClient bound to the FastAPI app with overridden dependencies."""

    def _override_settings():
        return test_settings

    def _override_dm():
        return dataset_manager

    app.dependency_overrides[_get_dm] = _override_dm
    app.dependency_overrides[_get_settings] = _override_settings

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac

    app.dependency_overrides.clear()
