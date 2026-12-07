# anna-grep

Mały, lokalny pomocnik dla agentów programistycznych: po opisie zadania znajduje w repozytorium pliki i zakresy linii, które trzeba przeczytać. Ma działać jako serwer MCP (Claude Code, Codex, OpenCode).

**Status:** w budowie. Harness ewaluacji ma wzorzec (gold), metryki i pierwszy baseline bez modelu ([wynik na `dev-tune`](eval/results/rg-dev-tune.md)). Modelu jeszcze nie ma.

Cel i przyjęte decyzje: [DECISIONS.md](DECISIONS.md).

## Uruchomienie (dla deweloperów)

Wymagany [uv](https://docs.astral.sh/uv/). Działa na macOS i Linuksie.

```bash
uv sync
```

```bash
uv run pytest
```

```bash
uv run ruff check && uv run ruff format --check
```

Baseline bez modelu (sam `rg`, D-022) na podziale `dev-tune` i jego raport. Pierwsze uruchomienie pobiera zbiór i płytkie kopie repozytoriów do `eval/` (ok. 0,8 GB dla `dev-tune`):

```bash
uv run python -m anna_grep.harness.run_baseline --system rg --split dev-tune
```

```bash
uv run python -m anna_grep.harness.score eval/results/rg-dev-tune.predictions.jsonl
```

Notatki z researchu: [docs/research/](docs/research/README.md).

## Licencja

Kod: MIT, zobacz [LICENSE](LICENSE).
