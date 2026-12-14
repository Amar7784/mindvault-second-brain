import shutil
from pathlib import Path

import pytest

from app.brain import SecondBrain
from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VAULTS = ROOT / "data" / "vaults"


def make_settings(data_dir: Path, **overrides) -> Settings:
    return Settings(_env_file=None, llm_provider="extractive", embedding_provider="tfidf",
                    ocr_provider="rapidocr", data_dir=data_dir, **overrides)


@pytest.fixture(scope="session")
def built_data(tmp_path_factory) -> Path:
    """Sample vaults, indexed once per test run (OCR is the slow part)."""
    data = tmp_path_factory.mktemp("built") / "data"
    shutil.copytree(SAMPLE_VAULTS, data / "vaults")
    SecondBrain(make_settings(data)).vaults.load_all()
    return data


@pytest.fixture
def data_dir(built_data, tmp_path) -> Path:
    """A fresh copy of the indexed sample data for each test, so tests can change it."""
    data = tmp_path / "data"
    shutil.copytree(built_data / "vaults", data / "vaults")
    shutil.copytree(built_data / "index", data / "index")
    return data


@pytest.fixture
def settings(data_dir) -> Settings:
    return make_settings(data_dir)


@pytest.fixture
def brain(settings) -> SecondBrain:
    b = SecondBrain(settings)
    b.vaults.load_all()
    return b
