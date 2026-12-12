"""Shared pytest fixtures for the AI Agent Social Network test suite."""

from collections.abc import Iterator
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Provide a FastAPI TestClient with lifespan hooks enabled."""
    with TestClient(app) as test_client:
        yield test_client
