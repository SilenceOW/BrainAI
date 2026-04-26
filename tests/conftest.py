"""Shared pytest configuration and fixtures.
Loads .env at test session start so DATABASE_URL / OPENROUTER_API_KEY are available."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv


def pytest_configure(config):
    load_dotenv(Path(__file__).parent.parent / ".env")
    os.environ.setdefault("REDIS_URL", "redis://localhost:6380/0")


@pytest.fixture(scope="session")
def anyio_backend():
    return "asyncio"
