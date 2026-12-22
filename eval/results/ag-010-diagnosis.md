# AG-010: Diagnoza błędów MiniCPM5-2B bez treningu

Data: 2026-12-22.
Skrypt: `src/anna_grep/harness/diagnose.py` (`python -m anna_grep.harness.diagnose`).

## Tabela wyników

Kategorie per zadanie mogą się nakładać (np. zadanie z 2 plikami może mieć jeden plik niewidziany i drugi z błędnymi liniami).
Dla `fresh` użyto pliku `eval/results/fresh-exam/agent-minicpm5-2b-q4_k_s-fresh-path-none.predictions.jsonl` i `eval/tasks/gold_fresh.jsonl` z gałęzi `feat/fresh-exam` (`37df7f9`, PR #33).

| Zbiór | Zadania | Pliku nie było w wynikach | Plik był, brak w odpowiedzi | Plik dobry, linie złe | Ścieżka nie istnieje (narz. / finish) | `end_line` poza plikiem (narz. / finish) | Ucięte `grep` | Po limicie 50 (niewidz. / brak w odp.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev-tune` | 50 | 11 (22,0%) | 5 (10,0%) | 26 (52,0%) | 5 (10,0%) (4/1) | 2 (4,0%) (2/0), 2 wyw. / 0 fin. | 16/89 (18,0%) | 6/50 (12,0%), 8 wyw. (1 / 1) |
| `heldout` SWE-Gym | 120 | 48 (40,0%) | 32 (26,7%) | 64 (53,3%) | 7 (5,8%) (6/1) | 15 (12,5%) (12/3), 14 wyw. / 3 fin. | 57/251 (22,7%) | 18/120 (15,0%), 23 wyw. (6 / 13) |
| `fresh` (PR #33) | 206 | 53 (25,7%) | 33 (16,0%) | 121 (58,7%) | 24 (11,7%) (24/4) | 31 (15,0%) (26/5), 29 wyw. / 7 fin. | 73/314 (23,2%) | nie sprawdzono |

Kolumna **„Po limicie 50 (niewidz. / brak w odp.)”** liczy ucięte wywołania `grep`, w których plik wzorca pojawił się dopiero po 50. linii wyniku, a w nawiasie ile z tych zadań miało ten sam plik:
- **niewidziany** w całym przebiegu (`files_seen`): `1/50` (`dev-tune`, 2,0%) i `6/120` (`heldout`, 5,0%);
- **brak w odpowiedzi** końcowej (`locations`): `1/50` (`dev-tune`, 2,0%) i `13/120` (`heldout`, 10,8%).

To oznacza, że sam fakt wystąpienia pliku wzorca po 50. linii zawyża stratę — część zadań i tak odzyskuje ten plik w innej turze lub innym zapytaniu.

## Zalecana kolejność AG-011–AG-014

1. **AG-011** (funkcja i zakres linii wokół trafienia `grep`) — największa strata na wszystkich 3 zbiorach: w **52–59%** zadań plik jest w odpowiedzi, ale linie są niedokładne (F1 linii pliku < 1).
2. **AG-014** (`read` poza końcem pliku zwraca do EOF) — łatwa poprawka bez zmiany budżetu D-020; dotyczy **12,5%** zadań na `heldout` (15/120: 12 w narzędziach, 3 w `finish`) i **15,0%** na `fresh` (31/206: 26 w narzędziach, 5 w `finish`).
3. **AG-013** (mądrzejsza kolejność trafień `grep`) — plik wzorca pojawia się po 50. trafieniu w **12,0%** (`dev-tune`, 6/50) i **15,0%** (`heldout`, 18/120) zadań, z czego realnie **niewidziany** zostaje w **1/50 (2,0%)** i **6/120 (5,0%)** (brak w odpowiedzi: **1/50** i **13/120**). Na `fresh` udział uciętych `grep` jest podobny (23,2% vs 22,7% na `heldout`).
4. **AG-012** (podpowiedź przy nieistniejącej ścieżce) — na końcu: w narzędziach dotyczy 5,8–11,7% zadań, ale w samym `finish` tylko **1/50** (`dev-tune`), **1/120** (`heldout`) i **4/206** (`fresh`). Punkt (1) (`resolve` z podpowiedzią) można zrobić po AG-011/014/013; punkt (2) (dodatkowa próba `finish`) zmienia budżet D-020 i przy 0,8–2,0% zadań prawdopodobnie nie jest wart zmiany.

## Polecenia odtwarzające tabelę

```sh
uv run python -m anna_grep.harness.diagnose \
  --label "dev-tune" \
  --gold eval/tasks/gold.jsonl --split dev-tune \
  --predictions eval/results/sft-v3-v5/dev-tune/agent-minicpm5-2b-q4_k_s-dev-tune-path-none.predictions.jsonl \
  --work-dir eval/work --repos-dir eval/repos

uv run python -m anna_grep.harness.diagnose \
  --label "heldout SWE-Gym" \
  --gold eval/results/sft-v3-v5/heldout/gold.jsonl --split dev-tune \
  --predictions eval/results/sft-v3-v5/heldout/agent-minicpm5-2b-q4_k_s-dev-tune-path-none.predictions.jsonl \
  --work-dir eval/work --repos-dir eval/repos
```

Dla `fresh` (z PR #33, bez sprawdzania limitu 50 trafień, bo repozytoriów nie ma w `eval/work`):

```sh
git show 37df7f9:eval/tasks/gold_fresh.jsonl > /tmp/gold_fresh_ag010.jsonl
git show 37df7f9:eval/results/fresh-exam/agent-minicpm5-2b-q4_k_s-fresh-path-none.predictions.jsonl > /tmp/pred_fresh_ag010.jsonl
uv run python -m anna_grep.harness.diagnose \
  --label "fresh (PR #33)" \
  --gold /tmp/gold_fresh_ag010.jsonl --split fresh \
  --predictions /tmp/pred_fresh_ag010.jsonl
rm -f /tmp/gold_fresh_ag010.jsonl /tmp/pred_fresh_ag010.jsonl
```

## Nie sprawdzone

- Liczba plików wzorca zgubionych przez limit 50 trafień na `fresh` (repozytoria z PR #33 nie są pobrane w `eval/work/` ani `eval/repos/`).
- Rozbicie kategorii „plik dobry, linie złe” na precyzję vs kompletność (do sprawdzenia przy realizacji AG-011).
