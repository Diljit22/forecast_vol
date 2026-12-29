"""Locate the repository root and resolve config-relative paths."""

from __future__ import annotations

from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Return the nearest parent that contains pyproject.toml and configs/."""
    here = (start or Path.cwd()).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "configs").is_dir():
            return candidate
    return here


def repo_path(*parts: str) -> Path:
    """Join path parts onto the repository root."""
    return find_repo_root().joinpath(*parts)
