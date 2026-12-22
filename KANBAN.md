# anna-grep — tablica zadań

Aktualizacja: 2026-12-22. Źródło prawdy o statusie i właścicielu pracy.

Cel, architektura i decyzje: [DECISIONS.md](DECISIONS.md).
Uruchomienie i interfejs CLI: [README.md](README.md).
Notatki z researchu: [docs/research/](docs/research/README.md).

## Zasady przejmowania

1. Przed edycją sprawdź `git status` i tę tablicę.
2. Weź zadanie z „Gotowe do wzięcia”: ustaw właściciela (`Claude Code`, `OpenCode`, `Antigravity`, `Codex`, `Maciej`) i przenieś do „W toku”. Zapisz to przed zmianami w kodzie.
3. Jedno zadanie ma jednego właściciela. Nie cofaj zmian innych osób/agentów.
4. Szanuj zakres plików. Zmiana wspólnego interfejsu (`locate`, `RepoTools`, `gold` / odcisk D-030) wymaga uzgodnienia z właścicielem zależnego zadania.
5. Przy ukończeniu wpisz dowód: komendę testową, wynik i numer PR / commit. „Przegląd” oznacza, że autor skończył, ale odbiór jeszcze trwa.
6. Jeśli pracujemy w różnych checkoutach lub worktree, sam Markdown nie jest blokadą: synchronizujemy tablicę przez Git przed przejęciem.

## W toku

Stan z 2026-12-22. Zakres i zasady pomiaru: sekcja „Nakładka na `grep`” niżej.

| ID | Zadanie | Właściciel | Stan |
|---|---|---|---|
| AG-011 | Pokazać funkcję wokół trafienia `grep` | niewpisany | gałąź `feat/ag-011-grep-scope`, zmiany jeszcze bez commita |
| AG-012 | Podpowiedź przy nieistniejącej ścieżce | Claude Code | PR #40 (roboczy), tylko punkt (1); punkt (2) czeka na zgodę Macieja |
| AG-013 | Mądrzejsza kolejność trafień `grep` | Claude Code | PR #41 (roboczy) |

## Gotowe do wzięcia

Zadania poza trenowaniem modelu (**1 zadanie = 1 PR**). Nie wymagają gotowego adaptera SFT/GRPO.

### 🔴 Trudne

| ID | Zadanie (1 PR) | Trudność | Zakres i warunek startu |
|---|---|---|---|
| AG-007 | Wsparcie innych języków niż Python w `--mode rg` | 🔴 Trudne | Brak blokad (nie ruszać zamrożonego benchmarku D-022 dla SWE-bench). Rozszerzyć `--mode rg` w [locate.py](src/anna_grep/locate.py) / [rg_baseline.py](src/anna_grep/baselines/rg_baseline.py) poza `*.py` (TS/JS, Go, Swift itd.) z oknami linii tam, gdzie nie ma Pythonowego `ast`. |
| AG-008 | Tryb serwera MCP (`anna-grep mcp`, stdio, read-only) | 🔴 Trudne | Decyzja Macieja, czy zostajemy przy serwerze MCP (jak w [README.md](README.md)), czy CLI `locate` + skill wystarczą. Jeśli tak: cienki serwer MCP po `stdio` wystawiający narzędzie `locate` nad `anna_grep.locate.locate`. |

### 🔧 Nakładka na `grep`: lepsze wyniki narzędzi dla modelu

Cel: model bez treningu częściej trafia we właściwe pliki i linie, bo narzędzia pokazują mu więcej. Wyszukiwanie dalej robi `rg`; bez indeksu i bez drugiego modelu. **Te zadania zamykamy przed treningiem RL (AG-ML-2)**, bo model przyzwyczaja się w treningu do swoich narzędzi.

AG-011–AG-014 są już zajęte (patrz „W toku”); ich wiersze niżej to opis zakresu. AG-015 czeka, aż się skończą.

Zasady wspólne:

- **Kolejność:** AG-010 i AG-016 zrobione. Teraz AG-011–AG-014 i AG-017 (w toku), potem AG-015.
- **Jedna zmiana na wariant**, za przełącznikiem domyślnie wyłączonym. Baseline `rg` (D-022) używa tego samego `RepoTools.grep`, więc jego wyniki muszą zostać identyczne.
- **Pomiar:** MiniCPM5-2B `Q4_K_S` bez treningu, na `dev-tune` (50) i 120 zadaniach odłożonych SWE-Gym; różnica parami z 95% CI. Można mierzyć na Colabie ([notebooks/measure_colab.ipynb](notebooks/measure_colab.ipynb)), ale wariant i punkt odniesienia muszą iść na tym samym GPU (D-044). Świeżych zadań z GitHuba (`fresh`, 206) nie używamy do strojenia, tylko raz w AG-015. Pierwszy pomiar na nim: D-058.
- **Kiedy zostaje:** średnie F1 plików i F1 linii z obu zbiorów razem nie spadają, a przynajmniej jedno rośnie. Podajemy też awarie, tokeny promptu i czas, bo dłuższy wynik narzędzia spowalnia model.

| ID | Zadanie (1 PR) | Trudność | Zakres i warunek startu |
|---|---|---|---|
| AG-011 | Pokazać funkcję wokół trafienia `grep` | 🟡 Średnie | Po AG-010. W [tools.py](src/anna_grep/tools.py) dla plików `.py` dopisać do trafienia nazwę i zakres linii funkcji lub klasy, np. `funkcja union, linie 920–944`. Zakresy liczy już `find_spans` w [regions.py](src/anna_grep/harness/regions.py), ale nie zmieniać tego pliku: wchodzi do odcisku D-030. Plik z błędem składni albo w innym języku: samo trafienie, jak dziś. Cel: F1 linii. |
| AG-012 | Podpowiedź przy nieistniejącej ścieżce | 🟡 Średnie | Po AG-010. (1) `resolve` w [tools.py](src/anna_grep/tools.py): do błędu „nie ma takiej ścieżki” dodać do 3 najbliższych istniejących plików. (2) `finish` w [loop.py](src/anna_grep/agent/loop.py): gdy żadna pozycja nie jest poprawna, zwrócić powód z podpowiedzią i dać jedną próbę poprawki. Pętla nie podmienia ścieżki sama. Punkt (2) zmienia budżet D-020, więc wymaga wpisu w DECISIONS.md i **zgody Macieja**. Podpowiedzi tylko z repozytorium, bez `.git` i plików ignorowanych. |
| AG-013 | Mądrzejsza kolejność trafień `grep` | 🟡 Średnie | Po AG-010. Dziś trafienia są ułożone alfabetycznie i ucinane po 50, więc właściwy plik może wypaść tylko przez swoją nazwę. Grupować po plikach, ograniczyć trafienia z jednego pliku, dać kod przed testami i dokumentacją, a przy ucięciu podać liczbę trafień w pominiętych plikach. Kolejność musi być powtarzalna. |
| AG-014 | `read` poza końcem pliku zwraca to, co jest | 🟢 Łatwe | Po AG-010. Dziś `end_line 420` w pliku o 417 liniach to błąd i stracone wywołanie. Zwrócić linie do końca z jawną informacją „plik ma 417 linii”. `start_line` poza plikiem dalej jest błędem. |
| AG-017 | `finish` zapisany literałem Pythona zamiast JSON-em | 🟡 Średnie | MiniCPM5 sam pisze listę jak w Pythonie, a llama-server wymusza JSON. Wariant `--answer-format python` w kroku tylko-odpowiedź, z tym samym limitem 10 pozycji (D-041). Zostaje, jeśli nie jest gorszy, bo trening i produkt mają wtedy ten sam zapis. |
| AG-015 | Złożenie najlepszych zmian i jeden pomiar na `fresh` | 🟡 Średnie | Po AG-011–AG-014 i AG-017. Włączyć razem warianty, które przeszły, sprawdzić, że razem nie są gorsze niż osobno, i zmierzyć raz na `fresh`. Wynik i wybrany zestaw narzędzi zapisać w DECISIONS.md. Od tej chwili narzędzia są zamrożone do końca RL. |

## Backlog

| ID | Zadanie | Trudność | Warunek startu / status |
|---|---|---|---|
| AG-ML-2 | Trening GRPO i ocena na nietkniętym `dev-select` / `test` | 🔴 Trudne | Czeka na zamrożenie narzędzi (AG-015). Warunek „najpierw dodatni SFT” (D-045, D-048) nie jest spełniony (D-056); do ponownej decyzji Macieja. |
| AG-ML-3 | ColGrep-Agent-2B z jego własnymi narzędziami na `fresh` | 🟡 Średnie | **Czeka na zgodę Macieja na instalację programu `colgrep`.** Dopiero to pokaże, ile dało RL firmy LightOn (D-058). W tym samym harnessie zmierzyć też zwykły MiniCPM5-2B. Pomiar tylko dla wiedzy o rywalu, bez strojenia naszych narzędzi na `fresh`. |
| AG-INT-1 | Integracja `anna-grep locate` jako adapter `mode="enrich"` w `windup-gate` | 🟡 Średnie | Po stronie `windup-gate` (`WG-022`); kontrakt JSON `schema_version=1` gotowy w PR #14. |

## Przegląd

| ID | Zadanie | Autor | Dowód |
|---|---|---|---|
| AG-014 | `read` poza końcem pliku zwraca to, co jest | OpenCode | PR #42, commit `fa7abc8`; `end_line` za końcem pliku przycinany do ostatniej linii z `[plik ma N linii]` (bez wpływu na `SeenLines`), `start_line` poza plikiem nadal błędem; `uv run --offline pytest -q`: 710 passed, 3 skipped, 2 deselected; `ruff check`, `ruff format --check`, `pyright --warnings` OK; recenzent `peer-pr-review`: PASS (runda 1/2). |

## Gotowe

| ID | Zadanie | Właściciel | Dowód |
|---|---|---|---|
| AG-001 | Naprawa 7 testów z shebangiem w [test_llama.py](tests/agent/test_llama.py) | OpenCode | PR #20, commit `62dab30`; wrapper `#!/bin/sh` w `_python_script` (D-045); `pytest tests/agent/test_llama.py` z interpreterem w ścieżce ze spacją: 55 passed; pełne `pytest -m 'not data' --cov=anna_grep`: 427 passed, 3 skipped, pokrycie 84,66%; `ruff`, `ruff format`, `pyright --warnings` OK. |
| AG-003 | `RepoTools.glob()` respektujące `.gitignore` i pomijające ciężkie katalogi | OpenCode | PR #22, commit `14cd47b`; glob czyta repo-lokalne `.gitignore`/`.ignore`/`.rgignore`, pomija `.git` (także `.GIT`), `.venv` i `node_modules`, nie odwiedza dowiązań katalogów i zachowuje D-016; moduł `src/anna_grep/globbing.py`; `uv run pytest -m 'not data'`: 446 passed, 3 skipped; `ruff check`, `ruff format --check`, `pyright --warnings` OK. |
| AG-010 | Diagnoza: gdzie model traci punkty | Antigravity | PR #36, squash `bec5689`; Gałąź `feat/ag-010-diagnose`; `src/anna_grep/harness/diagnose.py`, `tests/harness/test_diagnose.py`, raport [ag-010-diagnosis.md](eval/results/ag-010-diagnosis.md). Tabela dla `dev-tune` (50), `heldout` (120) i `fresh` (206, z PR #33). Kolejność: AG-011 → AG-014 → AG-013 → AG-012. |
| AG-009 | Porządki po przeglądzie PR #24 (nauczyciel) | Maciej / agenci | PR #38, squash `c34592a`; przegląd `peer-pr-review` 2/3 rund, `PASS`; po poprawkach z rundy 1 testy zmienionych modułów: 206 passed; `ruff`, `ruff format`, `pyright` OK. |
| AG-006 | Domknięcie pokrycia testami w `train/` i `run_baseline.py` | Antigravity | PR #37, commit `a81f7d0`; testy CLI i błędów w `test_trl_check.py`, `test_run_baseline_cli.py`, `test_tasks.py`, `test_sft.py`. Pokrycie: `trl_check.py` 36%→98%, `run_baseline.py` 71%→96%, `tasks.py` 53%→99%, `sft.py` 72%→90% (łącznie 58,41%→95,51%). Pełne `pytest -m 'not data' --cov=anna_grep`: 699 passed, 1 deselected, pokrycie 88,96%; `ruff check`, `ruff format --check`, `pyright --warnings` OK. |
| AG-016 | Dogrywka konkursu D-023: LFM3-1.7B i Qwen3.5-4B | Claude Code | PR #39, squash `0373d92`; D-059; `dev-select` 3 × 99 zadań, zostaje MiniCPM5-2B; na połączonym z `main` head: `uv run pytest -q` 708 passed, `ruff` i CI OK. |
| AG-ML-1 | Treningi SFT `sft-v2`–`sft-v5` i pomiary | Maciej / agenci | D-049, D-050, D-056; PR #18, #23, #28; żaden wariant nie jest pewnie lepszy od modelu bez treningu. |
| AG-004 | Opcjonalny fallback `agent → rg` w `locate` | Maciej / agenci | PR #32, squash `0ae4844`; `--fallback rg` w `cli.py` i `locate.py`, `fallback_used` + `fallback` w JSON; `pytest tests -m 'not data' -q`: 618 passed; `ruff`, `ruff format`, `pyright --warnings` OK; CLI check na zamkniętym porcie → `status: ok`, `mode: rg`, `fallback_used: true`. |
| AG-005 | `anna-grep serve --model ... [--lora ...]` | Claude Code | PR #31, squash `305958a`; `uv run pytest -m 'not data'`: 623 passed, 3 skipped; `ruff`, `ruff format`, `pyright --warnings` OK; próba na M2 Pro: `serve` z adapterem `sft-v3` → `locate` `status: ok` → SIGTERM, kod 0, bez osieroconego `llama-server`. CI po merge: Linux i macOS OK. |
| PR #10 | Zbieranie i selekcja przebiegów do SFT (rejection sampling) | Maciej / agenci | Commit `d99df80`, `anna_grep.train.collect` i `select`, testy i CI OK. |
| PR #11 | Naprawa wznawiania zbierania SFT (`meta` z krotką) | Maciej / agenci | Commit `35b8e70`, wznowienie `rs-strat600bx4.jsonl` po 39 próbach zadziałało czysto (D-047). |
| PR #12 | Trening SFT (LoRA) na Colabie i pomiar z adapterem (D-046) | Maciej / agenci | Commit `b0981fb`, `anna_grep.train.sft`, `notebooks/sft_colab.ipynb`, flaga `--lora` w `run_baseline`. |
| PR #13 | Zebrane dane SFT: 904 zadania, 326 przykładów (D-047) | Maciej / agenci | Commit `c22695d`, `eval/results/sft-strat300.jsonl` i `sft-strat600b.jsonl`. |
| PR #14 | Interfejs `locate` (Python + CLI JSON) i skill pod `windup-gate` | Maciej / agenci | Commit `120d7bf`, `src/anna_grep/locate.py`, `cli.py`, `.claude/skills/anna-grep/SKILL.md`, 63+ testów i security round OK. |
| PR #15 | Zaostrzenie CI: `ruff`, `pyright standard`, branch coverage, smoke test wheel | Maciej / agenci | Scalone przez PR #14 (`120d7bf`); `ubuntu-latest` i `macos-latest` zielone. |
| PR #17 | Przeniesienie PR #16 na `main`: jedno źródło `exclusion_reason` i odcisk D-030 | Antigravity | Commit `e299173` (cherry-pick `fbbda71`), usunięty duplikat `src/anna_grep/exclusions.py`, CI na `ubuntu-latest` (51 s) i `macos-latest` (1 m 20 s) zielone. |
| PR #21 | AG-002: aktualizacja README, wersja `0.1.0` i porządki w repo | OpenCode | `uv run --offline pytest -q` — 426 passed, 3 skipped, 2 deselected; `ruff check` i `ruff format --check` OK; CI `ubuntu-latest` i `macos-latest` zielone. Usunięte 22 zmergowane gałęzie i 2 martwe worktree (`anna-grep-d030`, `anna-grep-sft`); `feat/ag-001-shebang` i `feat/lora-scale` nietknięte. |

## Blokady

- AG-012 punkt (2): dodatkowa próba `finish` zmienia budżet D-020 i wymaga zgody Macieja.
- AG-ML-2: czeka na AG-015 i decyzję Macieja o warunku „najpierw dodatni SFT”.
- AG-ML-3: czeka na zgodę Macieja na instalację `colgrep`.

## Historia przekazania

- 2026-12-22: Porządki na tablicy: zmergowane zadania w „Gotowe”, AG-011–AG-014 w „W toku” (PR #40–#42 jeszcze niescalone).
- 2026-12-22: Egzamin `fresh` i pomiar ColGrep-Agent-2B zapisane (D-058). Następny krok: AG-016, potem AG-010. Treści zgłoszeń do `fresh` (`eval/cache/fresh/problems.jsonl`, poza gitem) leżą lokalnie w głównym katalogu projektu na Macu Macieja; bez nich podział `fresh` się nie uruchomi.
- 2026-12-20: Przeniesiono PR #16 na `main` jako PR #17 (`e299173`) oraz utworzono tablicę `KANBAN.md` w stylu `windup-gate/KANBAN.md` z 8 zadaniami rozwojowymi poza trenowaniem modelu (AG-001–AG-008) i backlogiem ML/integracji. Tylko dokumentacja; kod, dane i wagi bez zmian.
