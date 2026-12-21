"""Wspólne stałe limitów bez zależności od `pyarrow` / `unidiff`."""

from __future__ import annotations

from anna_grep.tools import Limits

MAX_FILES = 5  # D-029, D-015
DEFAULT_MAX_LINES = 200  # D-029, D-032
RG_MAX_MATCHES = 2000  # próg „nazwa zbyt ogólna” w baseline rg (D-022)

# Limity narzędzi baseline'u. Baseline nie ma kontekstu modelu, więc limity są szerokie;
# RG_MAX_MATCHES to próg algorytmu, a nie ochrona kontekstu.
RG_LIMITS = Limits(
    max_read_lines=100_000,
    max_grep_matches=RG_MAX_MATCHES,
    max_glob_results=1_000_000,
    max_line_chars=500,
    grep_timeout_s=60.0,
    glob_timeout_s=60.0,
)

# Limity narzędzi agenta: chronią kontekst małego modelu. Wartości to propozycja D-032,
# do sprawdzenia na dev-tune (raport podaje, ile wyników zostało uciętych).
AGENT_LIMITS = Limits(
    max_read_lines=200,
    max_grep_matches=50,
    max_glob_results=100,
    max_line_chars=300,
    grep_timeout_s=10.0,
    glob_timeout_s=10.0,
)
