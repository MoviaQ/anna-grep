# anna-grep

Mały, lokalny pomocnik dla agentów programistycznych: po opisie zadania znajduje w repozytorium pliki i zakresy linii, które trzeba przeczytać. Działa jako serwer MCP (Claude Code, Antigravity, OpenCode).

**Status:** eksperyment zakończony 2026-12-28 (D-066). Kod działa, ale nie jest dalej rozwijany.

- **Co powstało:** komenda [`anna-grep locate`](#wyszukiwanie-pojedynczego-zapytania-cli-i-integracja-z-windup-gate), serwer MCP, harness ewaluacji i trening MiniCPM5-2B metodą GRPO.
- **Co dał trening:** na 407 zadaniach `fresh-extra` F1 plików wzrosło z 0,627 do 0,697, a F1 linii z 0,397 do 0,482, ale czas zadania z 17 do 31 s. Drugi etap nie dał pewnej poprawy na tym zbiorze ([wyniki](eval/results/ag-rl-3/README.md)).
- **Czemu koniec:** w małej próbie agenci, którzy mieli narzędzie pod ręką, wybierali `grep` i kończyli szybciej.
- **Lekcja:** przed treningiem trzeba sprawdzić na prostej wersji narzędzia, czy agent w ogóle po nie sięga i czy na tym zyskuje.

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

## Wyszukiwanie pojedynczego zapytania (CLI i integracja z `windup-gate`)

Komenda `anna-grep locate` (moduły `anna_grep.locate` i `anna_grep.cli`) zwraca pojedynczy obiekt JSON na `stdout`, zgodny z kontraktem `ContextItem` w `windup-gate` (bez nowych zależności i bez osobnego serwera HTTP).

Serwer z przypiętym modelem uruchamia `anna-grep serve` (potrzebny zbudowany `llama-server`). Domyślnie używa wytrenowanego `anna-grep-minicpm5-2b-q4_k_s` (krok 300 GRPO wtopiony w `Q4_K_S`, 1,5 GB z GitHub Releases), pobiera plik do `~/.cache/anna-grep/models` (zmiana: `--models-dir`), sprawdza `sha256` i po uruchomieniu wypisuje wiersz JSON z `llama_url`. Działa do `Ctrl+C`:

```bash
uv run --offline --no-sync anna-grep serve \
  --llama-server /ścieżka/do/llama-server
```

Inny model można wybrać flagą `--model` (`--llama-quantize` jest potrzebne tylko przy pierwszym pobraniu bazowego `minicpm5-2b-q4_k_s`). Osobny adapter z treningu: `--lora adapter.gguf` (skala: `--lora-scale`). Inny port niż 8080: `--port`.

Z działającym lokalnym `llama-server` (wyłącznie `127.0.0.1` / `localhost`); `--model` domyślnie odpowiada `anna-grep-minicpm5-2b-q4_k_s` (z limitem 512 tokenów na turę z narzędziami, zmiana: `--tool-turn-tokens`):

```bash
uv run --offline --no-sync anna-grep locate \
  --workspace /ścieżka/do/repo \
  --query "Opis błędu albo zadania" \
  --mode agent \
  --llama-url http://127.0.0.1:8080 \
  --include-snippets
```

Szybki tryb bez modelu (deterministyczny `rg` dla Pythona oraz innych języków kodu z oknami linii tam, gdzie nie ma `ast`):

```bash
uv run --offline --no-sync anna-grep locate \
  --workspace /ścieżka/do/repo \
  --query 'Bug in `validate_answer`' \
  --mode rg \
  --include-snippets
```

Dla dłuższych opisów podaj `--query -` i przekaż treść na `stdin`. Kody wyjścia: `0` (`status: ok` albo `abstained`), `1` (`status: failed`, JSON nadal na `stdout`), `2` (błędne argumenty lub konfiguracja na `stderr`). Instrukcja dla agentów programistycznych: [.claude/skills/anna-grep/SKILL.md](.claude/skills/anna-grep/SKILL.md).

## Serwer MCP (`stdio`, tylko do odczytu)

Komenda `anna-grep mcp` (moduł `anna_grep.mcp`) wystawia narzędzie `locate` nad `anna_grep.locate.locate` bez nowych zależności. Komunikuje się po `stdio` (jedna linia JSON-RPC 2.0 na wiadomość; logi idą wyłącznie na `stderr`).

Domyślnie zwraca same ścieżki i zakresy linii (`include_snippets=false`), żeby oszczędzać tokeny dużego modelu. Z działającym `anna-grep serve` i jawnym fallbackiem na `rg`:

```json
{
  "mcpServers": {
    "anna-grep": {
      "command": "uv",
      "args": [
        "run", "--offline", "--no-sync",
        "--directory", "/ścieżka/do/anna-grep",
        "anna-grep", "mcp",
        "--workspace", "/ścieżka/do/repo",
        "--mode", "agent",
        "--fallback", "rg",
        "--llama-url", "http://127.0.0.1:8080",
        "--model", "minicpm5-2b-q4_k_s"
      ]
    }
  }
}
```

Żeby nie uruchamiać `anna-grep serve` ręcznie, dodaj do `args` flagę `--auto-serve` (AG-019). Przy pierwszym pytaniu serwer MCP sam uruchomi model na porcie z `--llama-url`, a po 600 s bez pytań (`--sleep-idle-seconds`) `llama-server` zwolni pamięć i obudzi się przy następnym. Wszyscy klienci z tym samym portem dzielą jeden model:

```json
"--auto-serve",
"--llama-server", "/ścieżka/do/llama-server",
"--lora", "/ścieżka/do/adapter.gguf"
```

`--lora` jest opcjonalne. Plik modelu musi już być na dysku: pierwsze pobranie zrób przez `anna-grep serve`, bo start ma limit 60 s. Jeśli na porcie działa inny program, inny model albo inny adapter (poznajemy go po sha256), narzędzie zgłasza błąd (albo przechodzi na `rg` z `--fallback rg`). Uśpiony serwer zostaje po zamknięciu klientów; zatrzymuje go `kill $(lsof -tiTCP:8080 -sTCP:LISTEN)`. Logi są zawsze w `~/.cache/anna-grep/`: `serve-<port>.log` i `llama-server-<port>.log`.

Bez modelu działa `--mode rg` (bez `--llama-url`, `--model` ani `--fallback`). Jeśli pominiesz `--workspace`, wywołanie narzędzia musi podać bezwzględną ścieżkę `workspace`; jeśli je ustawisz, narzędzie nie wyjdzie poza ten katalog (również przez `..` ani dowiązania symboliczne).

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

Pilot GRPO (D-060) działa na GPU w [notebooks/grpo_colab.ipynb](notebooks/grpo_colab.ipynb).
Dane i repozytoria zadań można sprawdzić bez GPU:

```bash
uv run python -m anna_grep.train.grpo --tasks eval/tasks/rl_train.jsonl \
    --tasks-sha256 e63569d2e0defb5fff4b721ad8c17a3b94f66f2569446c7f9ebb5542e597447b \
    --out eval/work/grpo-dry --max-steps 2 --prepare-only
```

## Licencja

Kod: MIT, zobacz [LICENSE](LICENSE).
