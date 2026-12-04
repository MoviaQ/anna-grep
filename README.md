# anna-grep

Mały, lokalny pomocnik dla agentów programistycznych: po opisie zadania znajduje w repozytorium pliki i zakresy linii, które trzeba przeczytać. Ma działać jako serwer MCP (Claude Code, Codex, OpenCode).

**Status:** w budowie. Na razie powstaje harness ewaluacji. Nie ma jeszcze żadnych wyników.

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

Notatki z researchu: [docs/research/](docs/research/README.md).

## Licencja

Kod: MIT, zobacz [LICENSE](LICENSE).
