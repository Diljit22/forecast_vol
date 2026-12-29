"""Lazy NYSE session-calendar loading.

The generated full-study JSON is optional. Importing this module never
reads a calendar file.
"""

from __future__ import annotations

import json
from pathlib import Path


def load_calendar(path: Path) -> dict[str, tuple[int, int]]:
    """Load day -> (open_ms, close_ms) from JSON."""
    calendar_path = Path(path)
    if not calendar_path.exists():
        raise FileNotFoundError(
            f"NYSE calendar JSON not found: {calendar_path}. "
            "Build the full-study calendar with `make build-sessions`, "
            "or point the sample demo at data/sample/calendar.json."
        )

    raw = json.loads(calendar_path.read_text())
    return {day: (int(span[0]), int(span[1])) for day, span in raw.items()}
