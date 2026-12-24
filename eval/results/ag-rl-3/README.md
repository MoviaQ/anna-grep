# AG-RL-3, etap 1: model przed treningiem i po 300 krokach GRPO

MiniCPM5-2B `Q4_K_S`, ten sam Mac (12 rdzeni, Metal), `temperature=0`, narzędzia `--grep-scope --grep-rank` (D-062), kod `ca62cd4`. Oba przebiegi w nocy 2026-12-24, jeden po drugim. Adapter: `ag-rl-3-300.gguf`, sha256 `d8aa9ad6…b44a0f`, 50 MB, poza gitem.

## Egzamin `fresh-extra` (407 zadań, 173 projekty)

Żaden projekt z testu nie występuje w `rl_mixed.jsonl` (1234 projekty treningowe) ani w `rebench_val.jsonl` (porównanie po nazwie repozytorium). Δ parami, 95% CI z losowania całych projektów. Tabela: `uv run python eval/results/ag-rl-3/compare.py`.

| | przed | po 300 krokach | Δ [CI] | lepiej / gorzej |
|---|---|---|---|---|
| F1 plików | 0,627 | 0,697 | **+0,070 [+0,046; +0,094]** | 104 / 28 |
| F1 linii | 0,397 | 0,482 | **+0,086 [+0,058; +0,114]** | 188 / 69 |
| F1 plików, 1 plik (241) | 0,694 | 0,770 | +0,076 [+0,044; +0,109] | 52 / 10 |
| F1 linii, 1 plik | 0,464 | 0,564 | +0,100 [+0,061; +0,142] | 101 / 34 |
| F1 plików, 2–5 plików (166) | 0,528 | 0,590 | +0,062 [+0,032; +0,094] | 52 / 18 |
| F1 linii, 2–5 plików | 0,299 | 0,364 | +0,065 [+0,027; +0,101] | 87 / 35 |
| awarie | 10 | 4 | | |
| mediana czasu zadania | 17,3 s | 31,0 s | | |
| tokeny modelu / zadanie | 354 | 721 | | |

**Wynik: model po treningu jest lepszy w wersji produktowej.** Wszystkie przedziały są powyżej zera.

**Koszt: jest wolniejszy.** Pisze około dwa razy więcej tokenów, a silnik liczył wolniej (61 zamiast 72 tokenów/s). Nie rozdzielono, ile z tego to osobno dołączony adapter, a ile obciążenie Maca.

## Walidacja w trakcie treningu (Colab A100, bf16)

150 zadań z osobnych projektów po 2 próby, temperatura 0,8. Trening trwał 14 469 s, szczyt pamięci karty 27,73 GB.

| krok | F1 plików | F1 linii | awarie na 300 |
|---|---|---|---|
| 0 | 0,725 | 0,413 | 3 |
| 100 | 0,740 | 0,418 | 5 |
| 200 | 0,737 | 0,435 | 1 |
| 300 | 0,756 | 0,463 | 1 |

Krok 300 wobec 0: pliki +0,030 [−0,005; +0,072], linie +0,050 [+0,020; +0,080].

## Nie sprawdzone

- Szybkość z adapterem wtopionym w plik modelu.
- Powtórka treningu z innym ziarnem: to wynik jednego przebiegu.
- Wznowienie z punktu 300 na nowej maszynie.

## Dane

Z przebiegów usunięto teksty modelu (`content`), bo cytowały cudze zgłoszenia. Do ponownego uruchomienia podziału `fresh-extra` potrzebny jest `eval/cache/fresh/problems_extra.jsonl` (poza gitem).
