# anna-grep — tablica zadań

Aktualizacja: 2026-12-28. Źródło prawdy o statusie i właścicielu pracy.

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

Stan z 2026-12-26. Zakres i zasady pomiaru: sekcja „Nakładka na `grep`” niżej.

| ID | Zadanie | Właściciel | Stan |
|---|---|---|---|
| AG-RL-9 | Na czym model po treningu się myli | Claude Code | Krok 800 na 150 zadaniach `rebench-val` (PR #61): 78 z kompletem plików, 47 częściowo, 11 z dobrym plikiem i złymi liniami, 14 bez dobrego pliku. Z 225 dobrych plików pominął 77: 40 widział w wynikach narzędzi, 37 nie. **Zostało:** jakie wzorce `grep` gubią te 37 i czemu 40 widzianych nie wybiera. **Gotowe, gdy** każdy rodzaj ma liczbę i propozycję: narzędzie, nagroda albo dane. |

## Gotowe do wzięcia

**1 zadanie = 1 PR.** Trening RL ma osobną sekcję; pozostałe zadania nie wymagają gotowego adaptera.

### 🎯 Trening RL: droga do poważnego treningu

Stan 2026-12-25: etap 2 doszedł do kroku 1300 (166 jednostek, ok. 16,60 USD). Na 150 zadaniach walidacyjnych krok 800 wobec 300: F1 plików 0,756 → 0,783, F1 linii 0,463 → 0,526. Od kroku 800 bez pewnej poprawy, a odpowiedzi wydłużyły się z 428 do 724 tokenów. **Egzamin produktowy (AG-RL-6) tej poprawy nie potwierdził: krok 800 nie jest lepszy od 300.** Kandydat do produktu: krok 800 z limitem 512 tokenów na turę (D-065); decyzja w AG-RL-7. Na 150 zadaniach `rebench-val` w ustawieniach egzaminu krok 800 wygrywa w liniach (+0,049 [+0,011; +0,087]), więc rozjazdu nie tłumaczą temperatura ani kwantyzacja, tylko inne zadania albo przypadek przy wyborze kroku. Zostało 31,45 jednostki, czyli ok. 3 h A100: starczy na próbę, nie na pełny trening. Kolejność: AG-RL-9 → AG-RL-4 → AG-RL-7 → AG-RL-10.

| ID | Zadanie (1 PR) | Trudność | Zakres i warunek startu |
|---|---|---|---|
| AG-RL-4 | Czemu model po treningu jest wolniejszy | 🟡 Średnie | 0 USD, na Macu bez innych pomiarów. Wtopić adapter z kroku 800 w model F16, skwantyzować do `Q4_K_S` tą samą wersją `llama.cpp` (`6e782a1`) i na małej próbce zadań porównać trzy wersje: bez adaptera, z adapterem osobno, z wtopionym. Wersje puszczać na przemian, bez innych obciążeń. Podać tokeny/s, tokeny modelu na zadanie i czas. **Gotowe, gdy** wiadomo, ile spowolnienia daje osobny adapter, a ile dłuższe odpowiedzi (354 → 721 tokenów na zadanie). Wtopiony model może odpowiadać inaczej, więc przed użyciem w produkcie zmierzyć też jego F1. |
| AG-RL-7 | Wytrenowany model domyślny w `locate` | 🟡 Średnie | Po AG-RL-4. Propozycja w D-065: krok 800 z limitem 512. **Do decyzji Macieja:** który krok wchodzi do produktu i gdzie trzymać plik (dziś adapter jest tylko na jego Dysku i Macu, nie w gicie). Potem: pobieranie z przypiętym sha256 i domyślne użycie w `serve` i `locate`. |
| AG-RL-10 | Wydanie modelu jako beta | 🟡 Średnie | Po AG-RL-6, AG-RL-4 i AG-RL-7. **Publikuje Maciej albo ktoś za jego wyraźną zgodą.** Opis modelu: co robi, wyniki przed i po, czas zadania, ograniczenia (Python, jeden przebieg treningu), źródła danych i licencje. |
| AG-RL-11 | Plan następnego treningu | 🔴 Trudne | Po AG-RL-6, AG-RL-8 i AG-RL-9. Jedna główna zmiana względem etapu 2, koszt i warunek przerwania przed startem. Trzy zasady: kara za zbędne pisanie, czytanie odpowiedzi modelu po krótkiej próbie, egzamin na Macu co kilkaset kroków i stop, gdy nie ma poprawy. Najpierw krótka próba. **Koszt do akceptacji Macieja.** |

### 🔧 Nakładka na `grep`: lepsze wyniki narzędzi dla modelu

Cel: model bez treningu częściej trafia we właściwe pliki i linie, bo narzędzia pokazują mu więcej. Wyszukiwanie dalej robi `rg`; bez indeksu i bez drugiego modelu. **Te zadania zamykamy przed treningiem RL (AG-RL-3)**, bo model przyzwyczaja się w treningu do swoich narzędzi.

Do AG-015 wchodzą AG-011 (`--grep-scope`, D-061) i AG-013 (`--grep-rank`); AG-014 działa zawsze. AG-012 i AG-017 nie wchodzą.

Zasady wspólne:

- **Kolejność:** AG-010–AG-014 i AG-016 zrobione, AG-015 i AG-017 zmierzone. Zestaw zamrożony (D-062).
- **Jedna zmiana na wariant**, za przełącznikiem domyślnie wyłączonym. Baseline `rg` (D-022) używa tego samego `RepoTools.grep`, więc jego wyniki muszą zostać identyczne.
- **Pomiar:** MiniCPM5-2B `Q4_K_S` bez treningu, na `dev-tune` (50) i 120 zadaniach odłożonych SWE-Gym; różnica parami z 95% CI. Można mierzyć na Colabie ([notebooks/measure_colab.ipynb](notebooks/measure_colab.ipynb)), ale wariant i punkt odniesienia muszą iść na tym samym GPU (D-044). Świeżych zadań z GitHuba (`fresh`, 206) nie używamy do strojenia, tylko raz w AG-015. Pierwszy pomiar na nim: D-058.
- **Kiedy zostaje:** średnie F1 plików i F1 linii z obu zbiorów razem nie spadają, a przynajmniej jedno rośnie. Podajemy też awarie, tokeny promptu i czas, bo dłuższy wynik narzędzia spowalnia model.

## Backlog

| ID | Zadanie | Trudność | Warunek startu / status |
|---|---|---|---|
| AG-ML-2 | Ocena wytrenowanego modelu na nietkniętym `test` | 🔴 Trudne | Po AG-RL-6, na modelu wybranym do produktu. |
| AG-ML-3 | ColGrep-Agent-2B z jego własnymi narzędziami na `fresh` | 🟡 Średnie | **Czeka na zgodę Macieja na instalację programu `colgrep`.** Dopiero to pokaże, ile dało RL firmy LightOn (D-058). W tym samym harnessie zmierzyć też zwykły MiniCPM5-2B. Pomiar tylko dla wiedzy o rywalu, bez strojenia naszych narzędzi na `fresh`. |
| AG-INT-1 | Integracja `anna-grep locate` jako adapter `mode="enrich"` w `windup-gate` | 🟡 Średnie | Po stronie `windup-gate` (`WG-022`); kontrakt JSON `schema_version=1` gotowy w PR #14. |

## Przegląd

| ID | Zadanie | Autor | Dowód |
|---|---|---|---|
| AG-020 | Opis narzędzia MCP mówi agentowi, kiedy wybrać `locate`, a kiedy `grep` | Claude Code | Gałąź `feat/ag-020-when-to-use`; `WHEN_TO_USE` w [mcp.py](src/anna_grep/mcp.py), test w [test_mcp.py](tests/test_mcp.py). Powód: sesja OpenCode w `crashdb` (2026-12-28) ani razu nie użyła `locate`. Próba na `crashdb`, po jednym przebiegu: przy pytaniu bez nazw ani Claude Haiku, ani DeepSeek nie wybrały `locate`, ze starym i z nowym opisem. |

## Gotowe

| ID | Zadanie | Właściciel | Dowód |
|---|---|---|---|
| AG-019 | Model uruchamia się sam przy pierwszym pytaniu MCP i zwalnia pamięć po 10 minutach | Claude Code | PR #63, squash `3b4a65f`; `--auto-serve` w `anna-grep mcp`, `--sleep-idle-seconds` w `serve` i `mcp`; [autostart.py](src/anna_grep/autostart.py), [test_autostart.py](tests/test_autostart.py). Pomiar `llama-server` na M2 Pro: 1494 MB po starcie i krótkim pytaniu, 90 MB po uśpieniu, pierwsza krótka odpowiedź po wybudzeniu 0,7 s. Próba z prawdziwym modelem: dwóch klientów naraz uruchomiło jeden serwer, po uśpieniu 111 MB, trzecie pytanie obudziło ten sam proces. |
| AG-008 | Tryb serwera MCP (`anna-grep mcp`, stdio, read-only) | Antigravity | PR #60, squash `880240a` (`feat/ag-008-mcp`, head `f33312c`, `peer-pr-review` 3/3 `PASS`); [mcp.py](src/anna_grep/mcp.py), [cli.py](src/anna_grep/cli.py), [test_mcp.py](tests/test_mcp.py), [README.md](README.md); bez nowych zależności (`dependencies = []`). `ruff check`, `ruff format --check`, `pyright --warnings` (0 errors) OK; `test_mcp` + `test_locate`: 54 passed (`f33312c`); pełne `pytest -m 'not data' --cov=anna_grep`: 868 passed, 1 deselected, pokrycie 89,64% (`b44dceb`). |
| AG-007 | Wsparcie innych języków niż Python w `--mode rg` | Antigravity | PR #59 (gałąź `feat/ag-007-rg-multilang`, commity `5e06a18`, `48934a9`); `RepoTools.grep(..., file_globs=...)` i `CODE_SUFFIXES`, `run_rg_baseline(..., multilang=True)` z oknami ±10 linii i scalaniem, wykluczenie `doc`/`docs` na dowolnym poziomie ścieżki (także dla `.py` w trybie `multilang`), D-022 i odcisk D-030 bez zmian. `peer-pr-review` 2/2 `PASS` (`t7r`); przed poprawką rundy 1 pełne `pytest -m 'not data and not network' --cov=anna_grep`: 854 passed, 4 skipped, pokrycie 88,84%, po poprawce `48934a9`: 141 passed, `ruff`, `format`, `pyright --warnings` OK, CI `ubuntu-latest` zielone; test CLI na tymczasowym repo TS/Go/Swift OK. |
| AG-RL-8 | Czemu odpowiedzi rosną i jak to zatrzymać | Claude Code | PR #61 i #62, D-065, [wyniki](eval/results/ag-rl-8/README.md). Model po treningu ma już pliki, ale rozpisuje się o zgłoszeniu. Limit 512 tokenów na turę: ok. 12% tokenów mniej bez widocznej straty trafności; dopisek w prompcie nie pomaga. Na 99 zadaniach `dev-select` kroki 800 i 1200 są równie trafne, a 800 pisze krócej. Krok 800 wobec modelu bez treningu: F1 plików 0,754 → 0,800, +0,045 [+0,010; +0,080]; linie niepewne; tokeny 250 → 537. |
| AG-RL-6 | Egzamin modelu po etapie 2 (krok 800) | Claude Code | PR #58, [wyniki](eval/results/ag-rl-3/README.md), `uv run python eval/results/ag-rl-3/compare.py`. 407 zadań `fresh-extra`, `Q4_K_S`. Krok 800 wobec 300: F1 plików −0,018 [−0,039; +0,003], F1 linii −0,003 [−0,027; +0,021], awarie 4 → 10, mediana 31 → 32 s. **Kroki 300 → 800 nie dały widocznej poprawy w wersji produktowej.** Wobec modelu bez treningu krok 800 jest pewnie lepszy (linie +0,083). |
| AG-RL-5 | Etap 2 treningu: kroki 300 → 1300 | Claude Code | PR #57 (kod `59af694`), Colab A100, 61 037 s, 166 jednostek; punkty co 100 kroków na Dysku Macieja. Krok 1300 wobec 800: F1 linii +0,002 [−0,026; +0,028], F1 plików 0,000 [−0,019; +0,018]. |
| AG-RL-3 | Poważny trening GRPO, etap 1 (300 kroków) i pomiar | Claude Code | Kod: PR #53, squash `02eba1f`; pomiar na 407 zadaniach: PR #55, squash `db432dd`; D-064, [wyniki](eval/results/ag-rl-3/README.md). |
| AG-RL-2 | 2000 nowych zadań z `nebius/SWE-rebench` + 150 walidacyjnych | Antigravity | Gałąź `feat/ag-rl-2-rebench`, PR #51, squash `4ce98ec`; przypięty `nebius/SWE-rebench@89cdfbab` (`filtered`, sha256 `b2f03721...`) w [dataset.py](src/anna_grep/harness/dataset.py); [rebench.py](src/anna_grep/train/rebench.py) z filtrami przecieków (również po nazwie repo), licencji (jawna lista `PERMISSIVE_LICENSES`), `llm_score`, linków `blob/...#L...` i `plan_files` (1–5 plików `.py`); `load_statements()` w [grpo.py](src/anna_grep/train/grpo.py) dla `swegym` i `rebench`. Zbudowane: [rebench_train.jsonl](eval/tasks/rebench_train.jsonl) (2000 zadań, 1223 repo, maks. 3/repo, sha256 `c2eced02...`) i [rebench_val.jsonl](eval/tasks/rebench_val.jsonl) (150 zadań, 76 rozłącznych repo, sha256 `4d71a08c...`). Bez filtra `no_signal` (brak przebiegów na Macu). |
| AG-RL-1 | Zapis odpowiedzi w treningu taki jak w produkcie | Claude Code | PR #50, squash `f0b53ab`; próba 2 kroków na L4: 0 zablokowanych z 32 (D-063). |
| AG-001 | Naprawa 7 testów z shebangiem w [test_llama.py](tests/agent/test_llama.py) | OpenCode | PR #20, commit `62dab30`; wrapper `#!/bin/sh` w `_python_script` (D-045); `pytest tests/agent/test_llama.py` z interpreterem w ścieżce ze spacją: 55 passed; pełne `pytest -m 'not data' --cov=anna_grep`: 427 passed, 3 skipped, pokrycie 84,66%; `ruff`, `ruff format`, `pyright --warnings` OK. |
| AG-003 | `RepoTools.glob()` respektujące `.gitignore` i pomijające ciężkie katalogi | OpenCode | PR #22, commit `14cd47b`; glob czyta repo-lokalne `.gitignore`/`.ignore`/`.rgignore`, pomija `.git` (także `.GIT`), `.venv` i `node_modules`, nie odwiedza dowiązań katalogów i zachowuje D-016; moduł `src/anna_grep/globbing.py`; `uv run pytest -m 'not data'`: 446 passed, 3 skipped; `ruff check`, `ruff format --check`, `pyright --warnings` OK. |
| AG-018 | Włączyć zamrożony zestaw w `locate` | OpenCode | PR #49, commit `0a23cfb`; `_run_agent` tworzy `RepoTools` z `grep_scope=True` i `grep_rank=True` (D-062), `--mode rg` bez zmian; `uv run pytest tests/test_locate.py -q`: 40 passed; pełne `pytest -m 'not data' --cov=anna_grep`: 803 passed, 1 deselected, pokrycie 89,48%; `ruff`, `ruff format`, `pyright --warnings` OK. |
| Pilot GRPO | Pętla treningowa, 667 zadań i pilot 20 kroków | Claude Code | PR #45, squash `abc885e`; 45 s na krok, 37,5 GB, nagroda 0,488 (punkt odniesienia 0,486), D-060 |
| AG-017 | `finish` zapisany literałem Pythona zamiast JSON-em | Claude Code | PR #46, squash `8e372f2`; zmierzone, nie wchodzi do AG-015 (D-061) |
| AG-015 | Złożenie najlepszych zmian i jeden pomiar na `fresh` | Claude Code | PR #46, squash `8e372f2`; zestaw `--grep-scope --grep-rank` zamrożony (D-062) |
| AG-011 | Pokazać funkcję wokół trafienia `grep` | Maciej / agenci | PR #44, squash `b075d18`; przełącznik `--grep-scope`. Na 170 zadaniach ([wyniki](eval/results/ag-017/README.md)) F1 plików +0,035 [+0,010; +0,061], F1 linii +0,013 [-0,012; +0,036]: **wchodzi do AG-015** (D-061). |
| AG-013 | Mądrzejsza kolejność trafień `grep` | Claude Code | PR #41, squash `655c42c`; przełącznik `--grep-rank`. Na 170 zadaniach ([wyniki](eval/results/ag-013/README.md)) F1 plików +0,027 [+0,002; +0,054], F1 linii +0,018 [-0,002; +0,041]: **wchodzi do AG-015**. |
| AG-014 | `read` poza końcem pliku zwraca to, co jest | OpenCode | PR #42, squash `e853c77`; działa zawsze, bez osobnego pomiaru. |
| AG-012 | Podpowiedź przy nieistniejącej ścieżce | Claude Code | PR #40; przełącznik `--path-hints`, domyślnie wyłączony. Na 170 zadaniach ([wyniki](eval/results/ag-012/README.md)) F1 plików bez zmian, F1 linii -0,001 [-0,004; +0,000]: **nie wchodzi do AG-015**. Punktu (2) (druga próba `finish`) nie robimy. |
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

- AG-ML-3: czeka na zgodę Macieja na instalację `colgrep`.
- AG-RL-7: czeka na decyzję Macieja, który krok i gdzie trzymać plik modelu.

## Historia przekazania

- 2026-12-26: AG-RL-8 zmierzone: kandydat to krok 800 z limitem 512 (D-065). Następny krok: AG-RL-9.
- 2026-12-25: Egzamin kroku 800 skończony (AG-RL-6): bez poprawy wobec kroku 300. Przebieg na `rebench-val` też skończony (PR #61). Następny krok: AG-RL-8.
- 2026-12-25: Etap 2 treningu skończony na kroku 1300, maszyna w Colabie wyłączona. Nowe zadania: AG-RL-8–AG-RL-11.
- 2026-12-24: PR #53 i #55 scalone, dalsze kroki rozpisane jako AG-RL-4–AG-RL-7. Następny: AG-RL-4. Żadna maszyna w Colabie nie działa.
- 2026-12-24: AG-RL-3, etap 1 (300 kroków) skończony i zmierzony w `Q4_K_S` na 407 zadaniach `fresh-extra`: F1 plików 0,627 → 0,697, F1 linii 0,397 → 0,482, oba 95% CI powyżej zera, ale czas zadania 17 → 31 s ([wyniki](eval/results/ag-rl-3/README.md)). Etap 2 czeka na decyzję i zgodę Macieja na koszt.
- 2026-12-23: Pilot GRPO przeszedł, PR #45 scalony. Następny krok: AG-RL-1 i AG-RL-2 (niezależne, można równolegle), potem AG-RL-3. Żadna maszyna w Colabie nie działa.
- 2026-12-22: Porządki na tablicy: zmergowane zadania w „Gotowe”, AG-011–AG-014 w „W toku” (PR #40–#42 jeszcze niescalone).
- 2026-12-22: Egzamin `fresh` i pomiar ColGrep-Agent-2B zapisane (D-058). Następny krok: AG-016, potem AG-010. Treści zgłoszeń do `fresh` (`eval/cache/fresh/problems.jsonl`, poza gitem) leżą lokalnie w głównym katalogu projektu na Macu Macieja; bez nich podział `fresh` się nie uruchomi.
- 2026-12-20: Przeniesiono PR #16 na `main` jako PR #17 (`e299173`) oraz utworzono tablicę `KANBAN.md` w stylu `windup-gate/KANBAN.md` z 8 zadaniami rozwojowymi poza trenowaniem modelu (AG-001–AG-008) i backlogiem ML/integracji. Tylko dokumentacja; kod, dane i wagi bez zmian.
