"""Project-local locations for ephemeral compiler files."""

from __future__ import annotations

import tempfile
from pathlib import Path


def project_temp_dir(category: str = "python") -> Path:
    """Return a writable project-local temporary directory.

    Keeping generated interchange files under ``.work`` makes a build
    self-contained and avoids dependence on a host-wide temporary directory.
    """

    root = Path(__file__).resolve().parents[2]
    directory = root / ".work" / "tmp" / category
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def temporary_directory(*, prefix: str, category: str = "python"):
    """Create a ``TemporaryDirectory`` below the project-local work area."""

    return tempfile.TemporaryDirectory(
        prefix=prefix,
        dir=project_temp_dir(category),
    )


def configure_test_temp_dir() -> None:
    """Direct standard-library temporary files used by tests under ``.work``."""

    tempfile.tempdir = str(project_temp_dir("tests"))
