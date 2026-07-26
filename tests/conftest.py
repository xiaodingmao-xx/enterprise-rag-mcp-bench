"""Pytest configuration and shared fixtures.

This module contains pytest configuration and fixtures that are shared
across all test modules.
"""

import sys
from pathlib import Path

import pytest

# Add the project root to the Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_TESTS_ROOT = Path(__file__).parent
_DIR_MARKERS = {"unit", "integration", "e2e"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark tests by their top-level directory (unit/integration/e2e).

    Live-API tests carry an explicit file-level ``llm`` marker instead; the
    default ``-m "not llm"`` in addopts keeps a bare ``pytest`` run offline
    and free. Select them explicitly with ``pytest -m llm`` when validating
    provider credentials.
    """
    for item in items:
        try:
            rel = Path(str(item.fspath)).resolve().relative_to(_TESTS_ROOT.resolve())
        except ValueError:
            continue
        top = rel.parts[0] if rel.parts else ""
        if top in _DIR_MARKERS:
            item.add_marker(getattr(pytest.mark, top))


@pytest.fixture
def project_root() -> Path:
    """Return the project root directory path.
    
    Returns:
        Path to the project root directory.
    """
    return PROJECT_ROOT


@pytest.fixture
def sample_documents_dir(project_root: Path) -> Path:
    """Return the sample documents directory path.
    
    Args:
        project_root: The project root directory path.
        
    Returns:
        Path to the sample documents directory.
    """
    return project_root / "tests" / "fixtures" / "sample_documents"


@pytest.fixture
def config_dir(project_root: Path) -> Path:
    """Return the config directory path.
    
    Args:
        project_root: The project root directory path.
        
    Returns:
        Path to the config directory.
    """
    return project_root / "config"
