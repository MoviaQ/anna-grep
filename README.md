# anna-grep

Mały, lokalny pomocnik dla agentów programistycznych: po opisie zadania znajduje w repozytorium pliki i zakresy linii, które trzeba przeczytać. Ma działać jako serwer MCP (Claude Code, Codex, OpenCode).

**Status:** w budowie. Harness ewaluacji ma wzorzec (gold), metryki i pierwszy baseline bez modelu ([wynik na `dev-tune`](eval/results/rg-dev-tune.md)). Modelu jeszcze nie ma.

Cel i przyjęte decyzje: [DECISIONS.md](DECISIONS.md).

## Uruchomienie (dla deweloperów)

Wymagane: [uv](https://docs.astral.sh/uv/) i [ripgrep](https://github.com/BurntSushi/ripgrep)
(`rg` w PATH — narzędzie `grep` agenta go wywołuje). Działa na macOS i Linuksie.

Instalacja ripgrepa:

```bash
brew install ripgrep           # macOS
sudo apt-get install ripgrep   # Debian/Ubuntu
```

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

Model bez treningu w pętli agenta (D-023, D-024). Potrzebny jest zbudowany `llama-server` z [llama.cpp](https://github.com/ggml-org/llama.cpp); plik modelu (przypięty, sprawdzany sha256) pobiera się sam do `eval/models/`. `--max-tasks 2` daje szybki test dymny:

```bash
uv run python -m anna_grep.harness.run_baseline --system agent --model qwen3-1.7b-q4_k_m --split dev-tune --llama-server /ścieżka/do/llama-server
```

Notatki z researchu: [docs/research/](docs/research/README.md).

## Trening (bramka TRL)

Zależności treningu (torch, transformers, TRL, peft) są w osobnej grupie, więc testy i CI ich
nie pobierają. Sonda sprawdza, czy model bazowy, jego szablon czatu i nasze narzędzia mieszczą
się w `GRPOTrainer`; pobiera tokenizer i konfigurację, nie wagi:

```bash
uv sync --group train
uv run --group train python -m anna_grep.train.trl_check
```

Jeden krok GRPO na syntetycznym repozytorium (pobiera 5 GB wag, kilka minut na M2 Pro):

```bash
uv run --group train python -m anna_grep.train.trl_step --device mps --num-generations 4
```

Wynik i zastrzeżenia: [D-045](DECISIONS.md).

## Licencja

Kod: MIT, zobacz [LICENSE](LICENSE).
