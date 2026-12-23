"""Wspólne stałe limitów bez zależności od `pyarrow` / `unidiff`."""

from __future__ import annotations

from anna_grep.tools import Limits

MAX_FILES = 5
DEFAULT_MAX_LINES = 200
RG_MAX_MATCHES = 2000

RG_LIMITS = Limits(
    max_read_lines=100_000,
    max_grep_matches=RG_MAX_MATCHES,
    max_glob_results=1_000_000,
    max_line_chars=500,
    grep_timeout_s=60.0,
    glob_timeout_s=60.0,
)

AGENT_LIMITS = Limits(
    max_read_lines=200,
    max_grep_matches=50,
    max_glob_results=100,
    max_line_chars=300,
    grep_timeout_s=10.0,
    glob_timeout_s=10.0,
)
