"""Shared fixtures: the models are trained once per test session into a temporary folder."""
import pytest
from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.services import AppService
from src.models.train import train_all


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    train_all(models_dir=folder)
    return folder


@pytest.fixture(scope="module")
def client(models_dir):
    app = create_app(lambda: AppService(models_dir=models_dir))
    with TestClient(app) as test_client:
        yield test_client
